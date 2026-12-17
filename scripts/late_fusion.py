"""Supplementary experiment 5b: late fusion of a metrics model and a text model.

    python scripts/late_fusion.py

Why: in experiment 5 the classifier is trained on fine-tuned embeddings of rows the
encoder was fine-tuned on, so training rows look more separable than held-out ones
(see `fit_auc_in_sample` in results/finetune_log). Late fusion avoids this: the
metrics model and the text model are trained separately on the training projects
and only their held-out probabilities are averaged.

For every outer fold k that has a fine-tuned model:
  * V = the fold's validation projects (held out from fine-tuning, inside the
    training projects). The metrics model (same classifier and grid choice as the
    metrics-only baseline in that fold) is refitted on train minus V to score V.
  * Fused score = mean of the two probabilities. The threshold maximizing MCC on V
    is applied to fold k, where the fused score uses the baseline's saved test
    predictions (model fitted on all training projects).
The same is done with the frozen-text ET/MLP as the text model, for comparison.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_DIR, PRED_DIR, RESULTS, SEED, append_fold_result,  # noqa: E402
                    best_threshold, evaluate, load_table, row_folds, save_predictions)
from run_models import build, fit_predict_et, fit_predict_mlp, text_features  # noqa: E402


def saved_probs(name, index):
    out = {}
    with (PRED_DIR / f"{name}.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            out[index[r["class_id"]]] = float(r["prob"])
    return out


def chosen_params():
    choice = {}
    with (RESULTS / "model_selection.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            choice[(r["config"], int(r["fold"]))] = r["chosen"]
    return choice


def main():
    table, _, metrics = load_table()
    y, groups = table["label"], table["project"]
    folds = row_folds(groups)
    index = {c: i for i, c in enumerate(table["class_id"])}
    choice = chosen_params()
    emb = np.load(EMBED_DIR / "codebert_frozen.npy")
    ft_folds = sorted(int(p.stem.removeprefix("fold")) for p in (RESULTS / "finetune_log").glob("fold*.json")
                      if (PRED_DIR / f"codebert-ft_allrows_fold{p.stem.removeprefix('fold')}.npy").exists())
    for model_name in ("et", "mlp"):
        base = saved_probs(f"{model_name}_metrics", index)
        frozen_text = saved_probs(f"{model_name}_text_frozen", index)
        for text_kind in ("ft", "frozen"):
            name = f"{model_name}_latefusion_{text_kind}"
            prob = np.full(len(y), np.nan)
            thresholds = {}
            for k in ft_folds:
                t0 = time.time()
                log = json.loads((RESULTS / "finetune_log" / f"fold{k}.json").read_text(encoding="utf8"))
                train = np.where(folds != k)[0]
                test = np.where(folds == k)[0]
                is_val = np.isin(groups[train], log["val_projects"])
                fit, val = train[~is_val], train[is_val]
                seed = SEED + k

                def refit(features, text, config):
                    X, metric_cols = build(features, metrics, text)
                    c = choice[(config, k)]
                    if model_name == "et":
                        return fit_predict_et(X[fit], y[fit], X[val], seed, [c])[c]
                    return fit_predict_mlp(X[fit], y[fit], X[val], seed, [c], metric_cols)[c]

                p_metrics_val = refit("metrics", None, f"{model_name}_metrics")
                p_metrics_test = np.array([base[i] for i in test])
                if text_kind == "ft":
                    p_all = np.load(PRED_DIR / f"codebert-ft_allrows_fold{k}.npy").astype(np.float64)
                    p_text_val, p_text_test = p_all[val], p_all[test]
                else:
                    text = text_features("frozen", k, emb, fit)
                    p_text_val = refit("text", text, f"{model_name}_text_frozen")
                    p_text_test = np.array([frozen_text[i] for i in test])
                fused_val = (p_metrics_val + p_text_val) / 2
                thresholds[k] = best_threshold(y[val], fused_val)
                prob[test] = (p_metrics_test + p_text_test) / 2
                tuned = evaluate(y[test], prob[test], thresholds[k])
                half = evaluate(y[test], prob[test], 0.5)
                append_fold_result(RESULTS / "fold_metrics.csv", {
                    "config": name, "model": model_name, "features": "late_fusion",
                    "encoder": text_kind, "fold": k, "n_test": len(test),
                    "pos_rate": round(float(y[test].mean()), 4), "auc": tuned["auc"],
                    "f1": tuned["f1"], "mcc": tuned["mcc"], "threshold": thresholds[k],
                    "f1_at_0.5": half["f1"], "mcc_at_0.5": half["mcc"],
                    "seconds": round(time.time() - t0, 1)})
                print(f"{name:24s} fold {k}: AUC {tuned['auc']:.3f} F1 {tuned['f1']:.3f} "
                      f"MCC {tuned['mcc']:.3f} (t={thresholds[k]:.3f})", flush=True)
            done = ~np.isnan(prob)
            save_predictions(name, table["class_id"][done], folds[done], y[done], prob[done], thresholds)


if __name__ == "__main__":
    main()
