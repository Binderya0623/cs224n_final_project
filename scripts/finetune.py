"""Plan step 4: fine-tune CodeBERT with a classification head on identifier text only.

    python scripts/finetune.py --folds 0 1 2 ... [--epochs 2]

For every requested outer fold k:
  * Training projects = all projects outside fold k. About 10% of their rows,
    chosen as whole evaluation groups, are held out as a validation set used only to pick
    the decision threshold (maximum MCC) and to log progress. Fold k is never seen.
  * The model is CodeBERT + a RoBERTa-style head on the mean-pooled last hidden
    layer (same pooling as the frozen embeddings), trained with class-weighted
    cross-entropy (weights from the fine-tuning rows), AdamW, linear warmup/decay.
  * After training, all 65,278 classes are re-encoded with the fold's fine-tuned
    encoder. A 64-d PCA is fitted on the fold's training rows and saved as
    artifacts/embeddings/codebert_ft_fold{k}_pca64.npy for experiment 5
    (fine-tuned representations stay fold-specific).
Held-out scores are appended to results/fold_metrics.csv as config codebert-ft_text.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# transformers 5 would otherwise download and swap in kernels from the Hub on model.train()
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_DIR, PCA_DIM, PRED_DIR, RESULTS, SEED, append_fold_result,  # noqa: E402
                    best_threshold, evaluate, load_table, roc_auc, row_folds, row_groups)

MODEL = "microsoft/codebert-base"
DEVICE = torch.device("cuda")
LOG_DIR = RESULTS / "finetune_log"


class CodeBertClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL)
        h = self.encoder.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(0.1), torch.nn.Linear(h, h), torch.nn.Tanh(),
            torch.nn.Dropout(0.1), torch.nn.Linear(h, 2))

    def pooled(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1)

    def forward(self, ids, mask):
        return self.head(self.pooled(ids, mask))


def validation_groups(groups, train, k):
    """Whole training groups totalling ~10% of training rows (none larger than 15%)."""
    names, counts = np.unique(groups[train], return_counts=True)
    rng = np.random.RandomState(SEED + k)
    chosen, total, n = [], 0, len(train)
    for i in rng.permutation(len(names)):
        if counts[i] <= 0.15 * n and total < 0.10 * n:
            chosen.append(names[i])
            total += counts[i]
    return set(chosen)


def pad(batch_ids, pad_id):
    width = max(len(s) for s in batch_ids)
    x = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for r, s in enumerate(batch_ids):
        x[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    return x.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)


def make_batches(rows, lengths, batch_size, rng):
    """Length-bucketed batches: sort by noisy length, cut, shuffle batch order."""
    noisy = lengths[rows] + rng.uniform(0, 8, size=len(rows))
    ordered = rows[np.argsort(noisy)]
    batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def encode_all(model, ids, lengths, pad_id, budget):
    """Probabilities and mean-pooled fine-tuned embeddings for every row."""
    model.eval()
    order = np.argsort(lengths)[::-1]
    probs = np.zeros(len(ids), dtype=np.float64)
    emb = np.zeros((len(ids), model.encoder.config.hidden_size), dtype=np.float32)
    i = 0
    while i < len(order):
        bs = max(1, budget // int(lengths[order[i]]))
        batch = order[i:i + bs]
        x, mask = pad([ids[j] for j in batch], pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pooled = model.pooled(x, mask)
            logits = model.head(pooled)
        probs[batch] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        emb[batch] = pooled.float().cpu().numpy()
        i += bs
    return probs, emb


def run_fold(k, args, table, folds, ids, lengths, pad_id):
    t_start = time.time()
    torch.manual_seed(SEED + k)
    rng = np.random.RandomState(SEED + k)
    y, groups = table["label"], row_groups(table["project"])
    train = np.where(folds != k)[0]
    test = np.where(folds == k)[0]
    val_groups = validation_groups(groups, train, k)
    is_val = np.isin(groups, list(val_groups))
    fit = train[~is_val[train]]
    val = train[is_val[train]]
    val_projects = set(table["project"][val])

    model = CodeBertClassifier().to(DEVICE)
    n_pos = int(y[fit].sum())
    n_neg = len(fit) - n_pos
    weights = torch.tensor([len(fit) / (2 * n_neg), len(fit) / (2 * n_pos)], device=DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(s in n for s in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(s in n for s in no_decay)],
         "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=args.lr)
    steps = args.epochs * math.ceil(len(fit) / args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    log = {"fold": k, "fit_rows": len(fit), "val_rows": len(val), "test_rows": len(test),
           "val_groups": sorted(val_groups), "val_projects": sorted(val_projects),
           "class_weights": weights.tolist(),
           "epochs": [], "args": vars(args)}
    print(f"[fold {k}] fit {len(fit)} val {len(val)} ({sorted(val_projects)}) test {len(test)}",
          flush=True)
    for epoch in range(args.epochs):
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for step, batch in enumerate(make_batches(fit, lengths, args.batch, rng)):
            opt.zero_grad(set_to_none=True)
            width = int(lengths[batch].max())
            micro = max(1, args.token_budget // width)
            # weighted mean over the full batch, as if it were processed at once
            denom = float(weights.cpu().numpy()[y[batch]].sum())
            for s in range(0, len(batch), micro):
                part = batch[s:s + micro]
                x, mask = pad([ids[j] for j in part], pad_id)
                target = torch.tensor(y[part], device=DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, mask)
                loss = loss_fn(logits.float(), target) / denom
                loss.backward()
                total += loss.item() * denom
            seen += len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"[fold {k}] epoch {epoch} step {step} rows {seen}/{len(fit)} "
                      f"{seen / (time.time() - t0):.0f} rows/s", flush=True)
        model.eval()
        with torch.no_grad():
            vp, _ = encode_all(model, [ids[j] for j in val], lengths[val], pad_id, args.infer_budget)
        entry = {"epoch": epoch, "train_loss_per_row": total / len(fit),
                 "val_auc": roc_auc(y[val], vp), "seconds": round(time.time() - t0, 1)}
        log["epochs"].append(entry)
        print(f"[fold {k}] {entry}", flush=True)

    probs, emb = encode_all(model, ids, lengths, pad_id, args.infer_budget)
    threshold = best_threshold(y[val], probs[val])
    tuned = evaluate(y[test], probs[test], threshold)
    half = evaluate(y[test], probs[test], 0.5)
    log.update({"threshold": threshold, "test": tuned, "test_at_0.5": half,
                "fit_auc_in_sample": roc_auc(y[fit], probs[fit]),
                "val_auc": roc_auc(y[val], probs[val])})

    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(emb[train])
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBED_DIR / f"codebert_ft_fold{k}_pca{PCA_DIM}.npy",
            pca.transform(emb).astype(np.float32))
    log["pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    # every row's probability: in-sample for fine-tuning rows, held-out for the
    # validation projects and fold k (used by scripts/late_fusion.py and diagnostics)
    np.save(PRED_DIR / f"codebert-ft_allrows_fold{k}.npy", probs.astype(np.float32))
    with (PRED_DIR / f"codebert-ft_text_fold{k}.csv").open("w", encoding="utf8") as f:
        f.write("class_id,fold,label,prob,threshold\n")
        for j in test:
            f.write(f"{table['class_id'][j]},{k},{y[j]},{probs[j]:.6f},{threshold:.6f}\n")
    seconds = round(time.time() - t_start, 1)
    log["seconds"] = seconds
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"fold{k}.json").write_text(json.dumps(log, indent=2), encoding="utf8")
    append_fold_result(RESULTS / "fold_metrics.csv", {
        "config": "codebert-ft_text", "model": "codebert-ft", "features": "text", "encoder": "ft",
        "fold": k, "n_test": len(test), "pos_rate": round(float(y[test].mean()), 4),
        "auc": tuned["auc"], "f1": tuned["f1"], "mcc": tuned["mcc"], "threshold": threshold,
        "f1_at_0.5": half["f1"], "mcc_at_0.5": half["mcc"], "seconds": seconds})
    print(f"[fold {k}] TEST AUC {tuned['auc']:.3f} F1 {tuned['f1']:.3f} MCC {tuned['mcc']:.3f} "
          f"(t={threshold:.3f}); in-sample AUC {log['fit_auc_in_sample']:.3f}; {seconds}s", flush=True)
    del model, opt
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--token-budget", type=int, default=8192, help="padded tokens per micro-batch")
    ap.add_argument("--infer-budget", type=int, default=32768)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    table, _, _ = load_table()
    folds = row_folds(table["project"])
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(list(table["text"]), truncation=True, max_length=args.max_len)["input_ids"]
    lengths = np.array([len(s) for s in ids])
    for k in args.folds:
        run_fold(k, args, table, folds, ids, lengths, tok.pad_token_id)


if __name__ == "__main__":
    main()
