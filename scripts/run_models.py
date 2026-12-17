"""Plan steps 3 and 5 (classifier part): Extra Trees and a two-layer MLP on
metrics only, identifier embeddings only, and their concatenation.

    python scripts/run_models.py --encoder frozen          # experiments 1-3
    python scripts/run_models.py --encoder ft --features text both  # experiment 5

Protocol for every configuration and every outer fold k (10-fold cross-project):
  * train = all projects not in fold k; test = the projects of fold k.
  * PCA (768 -> 64) is fitted on the training rows only (frozen encoder). The
    fine-tuned encoder (scripts/finetune.py) stores projections that were already
    fitted on that fold's training rows.
  * Scaling (MLP only) is fitted inside each fit on its own training rows.
  * A 3-fold grouped split of the training projects gives out-of-fold predictions
    for a small hyperparameter grid. The candidate with the best mean inner-fold
    ROC AUC is kept, and the decision threshold maximizing MCC on its out-of-fold
    predictions is chosen. Fold k is never used for either choice.
  * The chosen model is refitted on all training rows and scored on fold k.
Per-fold scores go to results/fold_metrics.csv, the grid choices to
results/model_selection.csv and the predictions to artifacts/predictions.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_DIR, INNER_FOLDS, N_FOLDS, PCA_DIM, RESULTS, SEED,  # noqa: E402
                    append_fold_result, best_threshold, evaluate, inner_group_folds,
                    load_table, roc_auc, row_folds, row_groups, save_predictions, signed_log1p)

ET_FIXED = dict(n_estimators=500, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1)
ET_GRID = {"leaf1": 1, "leaf5": 5, "leaf20": 20}  # min_samples_leaf
MLP_HIDDEN, MLP_DROPOUT, MLP_BATCH, MLP_LR, MLP_WD = 256, 0.2, 512, 1e-3, 1e-4
MLP_GRID = {"ep3": 3, "ep10": 10, "ep30": 30}  # epochs (constant learning rate)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ classifiers
def fit_predict_et(Xtr, ytr, Xte, seed, candidates):
    out = {}
    for name in candidates:
        model = ExtraTreesClassifier(random_state=seed, min_samples_leaf=ET_GRID[name], **ET_FIXED)
        model.fit(Xtr, ytr)
        out[name] = model.predict_proba(Xte)[:, 1]
    return out


class TwoLayerMLP(torch.nn.Module):
    """Input -> 256 ReLU hidden units (dropout 0.2) -> one logit."""

    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, MLP_HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(MLP_DROPOUT),
            torch.nn.Linear(MLP_HIDDEN, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_mlp(Xtr, ytr, Xte, seed, candidates, metric_cols):
    """Signed log1p on metric columns, standardization fitted on Xtr, class-weighted BCE.

    One run with a constant learning rate; predictions are taken after each epoch
    count in `candidates`, so every snapshot equals a run of that length.
    """
    Xtr, Xte = Xtr.copy(), Xte.copy()
    if metric_cols:
        Xtr[:, :metric_cols] = signed_log1p(Xtr[:, :metric_cols])
        Xte[:, :metric_cols] = signed_log1p(Xte[:, :metric_cols])
    scaler = StandardScaler().fit(Xtr)
    Xtr = np.clip(scaler.transform(Xtr), -10, 10)
    Xte = np.clip(scaler.transform(Xte), -10, 10)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    xe = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
    model = TwoLayerMLP(xt.shape[1]).to(DEVICE)
    pos_weight = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), device=DEVICE)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WD)
    snapshots = {MLP_GRID[c]: c for c in candidates}
    out = {}
    for epoch in range(1, max(snapshots) + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen).to(DEVICE)
        for i in range(0, len(xt), MLP_BATCH):
            idx = perm[i:i + MLP_BATCH]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
        if epoch in snapshots:
            model.eval()
            with torch.no_grad():
                out[snapshots[epoch]] = torch.sigmoid(model(xe)).cpu().numpy()
    return out


# --------------------------------------------------------------------- features
def text_features(encoder, fold, emb, train, words=None):
    """64-d identifier representation for every row, fitted on fold's training rows.

    encoder "nolen" (supplementary 2b) first removes from the frozen vectors the part
    that a regression on log word count (and its square), fitted on the training
    rows, can predict, so that identifier length cannot be read off the text.
    """
    if encoder == "nolen":
        from sklearn.linear_model import LinearRegression
        lw = np.log1p(words.astype(np.float64))
        Z = np.column_stack([lw, lw ** 2])
        reg = LinearRegression().fit(Z[train], emb[train])
        emb = emb - reg.predict(Z)
    if encoder in ("frozen", "nolen"):
        pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(emb[train])
        return pca.transform(emb).astype(np.float64)
    path = EMBED_DIR / f"codebert_ft_fold{fold}_pca{PCA_DIM}.npy"
    return np.load(path).astype(np.float64)


def build(features, metrics, text):
    if features == "metrics":
        return metrics, metrics.shape[1]
    if features == "text":
        return text, 0
    return np.hstack([metrics, text]), metrics.shape[1]


def run_config(model_name, features, encoder, table, metrics, emb, folds, fold_list):
    name = f"{model_name}_{features}" + ("" if features == "metrics" else f"_{encoder}")
    grid = list(ET_GRID if model_name == "et" else MLP_GRID)
    y, groups = table["label"], row_groups(table["project"])
    prob = np.full(len(y), np.nan)
    thresholds = {}
    for k in fold_list:
        t0 = time.time()
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        words = np.array([len(t.split()) for t in table["text"]])
        text = None if features == "metrics" else text_features(encoder, k, emb, train, words)
        X, metric_cols = build(features, metrics, text)
        seed = SEED + k

        def fit_predict(tr, te, candidates):
            if model_name == "et":
                return fit_predict_et(X[tr], y[tr], X[te], seed, candidates)
            return fit_predict_mlp(X[tr], y[tr], X[te], seed, candidates, metric_cols)

        inner = inner_group_folds(groups[train], INNER_FOLDS)
        oof = {c: np.zeros(len(train)) for c in grid}
        inner_auc = {c: [] for c in grid}
        for j in range(INNER_FOLDS):
            preds = fit_predict(train[inner != j], train[inner == j], grid)
            for c in grid:
                oof[c][inner == j] = preds[c]
                inner_auc[c].append(roc_auc(y[train][inner == j], preds[c]))
        mean_auc = {c: float(np.mean(v)) for c, v in inner_auc.items()}
        chosen = max(grid, key=lambda c: (mean_auc[c], -grid.index(c)))
        thresholds[k] = best_threshold(y[train], oof[chosen])
        prob[test] = fit_predict(train, test, [chosen])[chosen]
        tuned = evaluate(y[test], prob[test], thresholds[k])
        half = evaluate(y[test], prob[test], 0.5)
        record = {"config": name, "model": model_name, "features": features,
                  "encoder": "-" if features == "metrics" else encoder, "fold": k,
                  "n_test": len(test), "pos_rate": round(float(y[test].mean()), 4),
                  "auc": tuned["auc"], "f1": tuned["f1"], "mcc": tuned["mcc"],
                  "threshold": thresholds[k], "f1_at_0.5": half["f1"], "mcc_at_0.5": half["mcc"],
                  "seconds": round(time.time() - t0, 1)}
        append_fold_result(RESULTS / "fold_metrics.csv", record)
        append_fold_result(RESULTS / "model_selection.csv", {
            "config": name, "fold": k, "chosen": chosen,
            **{f"inner_auc_{c}": round(v, 4) for c, v in mean_auc.items()}})
        print(f"{name:28s} fold {k}: AUC {tuned['auc']:.3f} F1 {tuned['f1']:.3f} "
              f"MCC {tuned['mcc']:.3f} ({chosen}, t={thresholds[k]:.3f}, {record['seconds']}s)",
              flush=True)
    done = ~np.isnan(prob)
    save_predictions(name, table["class_id"][done], folds[done], y[done], prob[done], thresholds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["frozen", "ft", "nolen"], default="frozen")
    ap.add_argument("--models", nargs="+", default=["et", "mlp"])
    ap.add_argument("--features", nargs="+", default=["metrics", "text", "both"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    args = ap.parse_args()
    table, _, metrics = load_table()
    folds = row_folds(table["project"])
    emb = None
    if args.encoder in ("frozen", "nolen") and set(args.features) - {"metrics"}:
        emb = np.load(EMBED_DIR / "codebert_frozen.npy")
        ids = (EMBED_DIR / "codebert_frozen_ids.txt").read_text(encoding="utf8").split()
        if ids != list(table["class_id"]):
            raise ValueError("Embedding rows are not aligned with class_text.csv")
    for model_name in args.models:
        for features in args.features:
            if args.encoder in ("ft", "nolen") and features == "metrics":
                continue
            run_config(model_name, features, args.encoder, table, metrics, emb, folds, args.folds)


if __name__ == "__main__":
    main()
