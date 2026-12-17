"""Plan step 5: results tables, paired Wilcoxon tests and embedding-metric analysis.

    python scripts/analyze.py

Reads results/fold_metrics.csv (last record per config and fold wins), the saved
held-out predictions and the frozen embeddings. Writes
  results/summary.csv, results/wilcoxon.csv, results/per_project_metrics.csv,
  results/per_project_wilcoxon.csv, results/embedding_metric_correlation.csv,
  results/pc_r2.csv, results/metric_r2_from_text.csv, results/results.md
  results/figures/*.png
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMBED_DIR, FIGURES, PCA_DIM, PRED_DIR, RESULTS, SEED, evaluate,  # noqa: E402
                    load_table, roc_auc, row_folds, signed_log1p)

SCORES = ("auc", "f1", "mcc")
LABELS = {
    "et_metrics": "ET · metrics", "mlp_metrics": "MLP · metrics",
    "et_text_frozen": "ET · text (frozen)", "mlp_text_frozen": "MLP · text (frozen)",
    "et_both_frozen": "ET · metrics+text (frozen)", "mlp_both_frozen": "MLP · metrics+text (frozen)",
    "et_text_nolen": "ET · text, length removed (frozen)",
    "et_both_nolen": "ET · metrics+text, length removed (frozen)",
    "codebert-ft_text": "CodeBERT fine-tuned head · text",
    "et_text_ft": "ET · text (fine-tuned)", "mlp_text_ft": "MLP · text (fine-tuned)",
    "et_both_ft": "ET · metrics+text (fine-tuned)", "mlp_both_ft": "MLP · metrics+text (fine-tuned)",
    "et_latefusion_frozen": "ET metrics ⊕ ET frozen text (late fusion)",
    "mlp_latefusion_frozen": "MLP metrics ⊕ MLP frozen text (late fusion)",
    "et_latefusion_ft": "ET metrics ⊕ fine-tuned head (late fusion)",
    "mlp_latefusion_ft": "MLP metrics ⊕ fine-tuned head (late fusion)",
    "length_only": "Word count only (no training)",
}
EXPERIMENT = {
    "et_metrics": "1", "mlp_metrics": "1", "et_text_frozen": "2", "mlp_text_frozen": "2",
    "et_both_frozen": "3", "mlp_both_frozen": "3", "codebert-ft_text": "4", "et_text_ft": "4",
    "mlp_text_ft": "4", "et_both_ft": "5", "mlp_both_ft": "5", "et_latefusion_frozen": "3b",
    "mlp_latefusion_frozen": "3b", "et_latefusion_ft": "5b", "mlp_latefusion_ft": "5b",
    "et_text_nolen": "2b", "et_both_nolen": "2b", "length_only": "ref",
}
ORDER = ["length_only", "et_metrics", "mlp_metrics", "et_text_frozen", "mlp_text_frozen",
         "et_text_nolen", "et_both_frozen", "mlp_both_frozen", "et_both_nolen",
         "et_latefusion_frozen", "mlp_latefusion_frozen",
         "codebert-ft_text", "et_text_ft", "mlp_text_ft", "et_both_ft", "mlp_both_ft",
         "et_latefusion_ft", "mlp_latefusion_ft"]
INITIAL = {"ref", "1", "2", "3"}


def encoder_of(cfg):
    if cfg == "length_only":
        return "ref"
    if cfg in ("et_metrics", "mlp_metrics"):
        return "metrics"
    return "ft" if cfg.endswith("_ft") or cfg.startswith("codebert-ft") else "frozen"


# (candidate, reference, family). Family "vs_metrics" is the proposal's Wilcoxon test.
COMPARISONS = [
    ("et_text_frozen", "et_metrics", "vs_metrics"), ("mlp_text_frozen", "mlp_metrics", "vs_metrics"),
    ("et_both_frozen", "et_metrics", "vs_metrics"), ("mlp_both_frozen", "mlp_metrics", "vs_metrics"),
    ("et_text_nolen", "et_metrics", "vs_metrics"), ("et_both_nolen", "et_metrics", "vs_metrics"),
    ("codebert-ft_text", "et_metrics", "vs_metrics"), ("codebert-ft_text", "mlp_metrics", "vs_metrics"),
    ("et_text_ft", "et_metrics", "vs_metrics"), ("mlp_text_ft", "mlp_metrics", "vs_metrics"),
    ("et_both_ft", "et_metrics", "vs_metrics"), ("mlp_both_ft", "mlp_metrics", "vs_metrics"),
    ("et_latefusion_frozen", "et_metrics", "vs_metrics"),
    ("mlp_latefusion_frozen", "mlp_metrics", "vs_metrics"),
    ("et_latefusion_ft", "et_metrics", "vs_metrics"), ("mlp_latefusion_ft", "mlp_metrics", "vs_metrics"),
    ("codebert-ft_text", "et_text_frozen", "ft_vs_frozen"),
    ("codebert-ft_text", "mlp_text_frozen", "ft_vs_frozen"),
    ("et_text_ft", "et_text_frozen", "ft_vs_frozen"), ("mlp_text_ft", "mlp_text_frozen", "ft_vs_frozen"),
    ("et_both_ft", "et_both_frozen", "ft_vs_frozen"), ("mlp_both_ft", "mlp_both_frozen", "ft_vs_frozen"),
    ("et_latefusion_ft", "et_latefusion_frozen", "ft_vs_frozen"),
    ("mlp_latefusion_ft", "mlp_latefusion_frozen", "ft_vs_frozen"),
    ("et_text_frozen", "length_only", "vs_length"), ("mlp_text_frozen", "length_only", "vs_length"),
    ("et_text_nolen", "length_only", "vs_length"), ("codebert-ft_text", "length_only", "vs_length"),
    ("et_text_nolen", "et_text_frozen", "vs_length"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT = {"metrics": "#257de0", "frozen": "#f47230", "ft": "#00b894", "ref": "#666666"}


# ---------------------------------------------------------------------- loading
def load_fold_metrics():
    with (RESULTS / "fold_metrics.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    latest = {}
    for r in rows:
        latest[(r["config"], int(r["fold"]))] = r
    out = defaultdict(dict)
    for (cfg, k), r in latest.items():
        out[cfg][k] = {s: float(r[s]) for s in SCORES} | {
            "threshold": float(r["threshold"]), "f1_at_0.5": float(r["f1_at_0.5"]),
            "mcc_at_0.5": float(r["mcc_at_0.5"]), "n_test": int(r["n_test"]),
            "pos_rate": float(r["pos_rate"])}
    return out


def load_predictions(cfg):
    paths = sorted(PRED_DIR.glob("codebert-ft_text_fold*.csv")) if cfg == "codebert-ft_text" \
        else [PRED_DIR / f"{cfg}.csv"]
    preds = {}
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                preds[r["class_id"]] = (float(r["prob"]), float(r["threshold"]))
    return preds


# ------------------------------------------------------------------- statistics
def paired_test(a, b):
    """Two-sided Wilcoxon signed-rank on paired values, plus rank-biserial effect size."""
    d = np.asarray(a) - np.asarray(b)
    nz = d[d != 0]
    if len(nz) == 0:
        return float("nan"), 0.0
    p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    # average ranks for ties in |d|
    absd = np.abs(nz)
    for v in np.unique(absd):
        ranks[absd == v] = ranks[absd == v].mean()
    w_plus, w_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return float(p), float((w_plus - w_minus) / (w_plus + w_minus))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def mean_sd(v):
    """Mean and sample SD ignoring NaN; NaN when nothing is left (no warning)."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def fmt(x, digits=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def fmt_p(p):
    if p is None or np.isnan(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# --------------------------------------------------------------------- figures
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_scores(fm, configs, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(configs) + 1.4), sharey=True)
    ypos = np.arange(len(configs))[::-1]
    for ax, s in zip(axes, SCORES):
        style(ax)
        for y, cfg in zip(ypos, configs):
            enc = encoder_of(cfg)
            vals = np.array([v[s] for v in fm[cfg].values()])
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(vals, y + jitter, s=9, color="#9c9c9c", alpha=0.8, linewidths=0, zorder=2)
            ax.scatter([vals.mean()], [y], s=64, color=SLOT[enc], edgecolors="white",
                       linewidths=1.5, zorder=3)
            ax.text(vals.mean(), y + 0.3, f"{vals.mean():.3f}", ha="center", va="bottom",
                    fontsize=7, color=INK)
        ax.set_title(s.upper() if s != "f1" else "F1 (defective class)", fontsize=10, color=INK,
                     loc="left")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([LABELS[c] for c in configs], fontsize=8, color=INK)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=c, label=l)
               for l, c in (("Metrics only", SLOT["metrics"]), ("Frozen CodeBERT", SLOT["frozen"]),
                            ("Fine-tuned CodeBERT", SLOT["ft"]), ("Word count reference", SLOT["ref"]))]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=4, color="#9c9c9c",
                              label="Single held-out fold"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8,
               labelcolor=INK2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("10-fold cross-project scores (large dot = mean over folds)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(rho, metric_names, n_pc, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#b5292a"])
    fig, ax = plt.subplots(figsize=(14, 4.2))
    im = ax.imshow(rho[:n_pc], aspect="auto", cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(n_pc))
    ax.set_yticklabels([f"PC{i + 1}" for i in range(n_pc)], fontsize=7, color=INK2)
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, rotation=90, fontsize=6, color=INK2)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Spearman ρ", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    ax.set_title(f"Spearman correlation: first {n_pc} PCs of frozen identifier embeddings × 66 OOD metrics",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_r2(r2, var, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    x = np.arange(1, len(r2) + 1)
    ax.bar(x, r2, width=0.7, color=SLOT["metrics"], linewidth=0)
    ax.set_xlabel("Principal component of frozen embeddings (ordered by explained variance)",
                  fontsize=8, color=INK2)
    ax.set_ylabel("R² from 66 metrics", fontsize=8, color=INK2)
    ax.set_ylim(0, 1)
    ax.set_xlim(0.3, len(r2) + 0.7)
    share = float((r2 * var).sum() / var.sum())
    ax.set_title(f"How much of each embedding component the 66 metrics explain linearly "
                 f"(variance-weighted share: {share:.1%})", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_lengths(words, y, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    style(ax)
    bins = np.logspace(0, np.log10(words.max() + 1), 45)
    for lab, name, color in ((0, "Not defective", SLOT["metrics"]), (1, "Defective", SLOT["frozen"])):
        w = words[y == lab]
        ax.hist(w + 1, bins=bins, weights=np.full(len(w), 1 / len(w)), histtype="step",
                linewidth=2, color=color, label=f"{name} (median {np.median(w):.0f} words)")
    ax.set_xscale("log")
    ax.set_xlabel("Words of identifier text per class (+1, log scale)", fontsize=8, color=INK2)
    ax.set_ylabel("Share of classes in bin", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_title("Identifier text length by label", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------ main
def main():
    import matplotlib
    matplotlib.use("Agg")
    FIGURES.mkdir(parents=True, exist_ok=True)
    table, metric_names, X = load_table()
    y, projects = table["label"], table["project"]
    folds = row_folds(projects)
    words = np.array([len(t.split()) for t in table["text"]])
    fm = load_fold_metrics()

    # Reference: identifier word count as a raw score (no model, no threshold tuning on test).
    fm["length_only"] = {}
    for k in sorted(set(folds)):
        te = folds == k
        auc = roc_auc(y[te], words[te])
        thr = np.median(words[folds != k])
        ev = evaluate(y[te], words[te].astype(float), thr)
        fm["length_only"][k] = {"auc": auc, "f1": ev["f1"], "mcc": ev["mcc"], "threshold": thr,
                                "f1_at_0.5": float("nan"), "mcc_at_0.5": float("nan"),
                                "n_test": int(te.sum()), "pos_rate": float(y[te].mean())}

    configs = [c for c in ORDER if c in fm]
    all_folds = sorted(set(folds))

    # ---- summary table
    summary = []
    for cfg in configs:
        ks = sorted(fm[cfg])
        row = {"config": cfg, "label": LABELS[cfg], "experiment": EXPERIMENT[cfg], "folds": len(ks)}
        for s in SCORES + ("f1_at_0.5", "mcc_at_0.5"):
            v = np.array([fm[cfg][k][s] for k in ks])
            row[f"{s}_mean"], row[f"{s}_sd"] = mean_sd(v)
        summary.append(row)
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # ---- paired Wilcoxon over folds
    tests = []
    for cand, ref, fam in COMPARISONS:
        if cand not in fm or ref not in fm:
            continue
        ks = sorted(set(fm[cand]) & set(fm[ref]))
        rec = {"candidate": cand, "reference": ref, "family": fam, "n_folds": len(ks)}
        for s in SCORES:
            a = np.array([fm[cand][k][s] for k in ks])
            b = np.array([fm[ref][k][s] for k in ks])
            p, r = paired_test(a, b) if len(ks) >= 5 else (float("nan"), float("nan"))
            rec |= {f"{s}_mean_diff": float(np.mean(a - b)), f"{s}_median_diff": float(np.median(a - b)),
                    f"{s}_wins": int(np.sum(a > b)), f"{s}_losses": int(np.sum(a < b)),
                    f"{s}_p": p, f"{s}_rank_biserial": r}
        tests.append(rec)
    for fam in {t["family"] for t in tests}:
        idx = [i for i, t in enumerate(tests) if t["family"] == fam]
        for s in SCORES:
            adj = holm([tests[i][f"{s}_p"] for i in idx])
            for i, a in zip(idx, adj):
                tests[i][f"{s}_p_holm"] = float(a)
    with (RESULTS / "wilcoxon.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        w.writerows(tests)

    # ---- per-project (supplementary, 36 groups) from saved predictions
    id_index = {cid: i for i, cid in enumerate(table["class_id"])}
    per_project = defaultdict(dict)
    pp_rows = []
    for cfg in configs:
        if cfg == "length_only":
            continue
        preds = load_predictions(cfg)
        if not preds:
            continue
        rows = np.array([id_index[c] for c in preds])
        prob = np.array([v[0] for v in preds.values()])
        thr = np.array([v[1] for v in preds.values()])
        for p in sorted(set(projects[rows])):
            m = projects[rows] == p
            yy = y[rows][m]
            ev = evaluate(yy, prob[m] - thr[m], 0.0)
            per_project[cfg][p] = ev
            pp_rows.append({"config": cfg, "project": p, "fold": int(folds[rows][m][0]),
                            "n": int(m.sum()), "pos_rate": float(yy.mean())} | ev)
    with (RESULTS / "per_project_metrics.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(pp_rows[0]))
        w.writeheader()
        w.writerows(pp_rows)
    pp_tests = []
    for cand, ref, fam in COMPARISONS:
        if cand not in per_project or ref not in per_project:
            continue
        common = sorted(set(per_project[cand]) & set(per_project[ref]))
        rec = {"candidate": cand, "reference": ref, "family": fam}
        for s in SCORES:
            pairs = [(per_project[cand][p][s], per_project[ref][p][s]) for p in common
                     if not (np.isnan(per_project[cand][p][s]) or np.isnan(per_project[ref][p][s]))]
            a, b = np.array(pairs).T if pairs else (np.array([]), np.array([]))
            p, r = paired_test(a, b) if len(a) >= 5 else (float("nan"), float("nan"))
            rec |= {f"{s}_n": len(a), f"{s}_median_diff": float(np.median(a - b)) if len(a) else float("nan"),
                    f"{s}_wins": int(np.sum(a > b)), f"{s}_losses": int(np.sum(a < b)),
                    f"{s}_p": p, f"{s}_rank_biserial": r}
        pp_tests.append(rec)
    with (RESULTS / "per_project_wilcoxon.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(pp_tests[0]))
        w.writeheader()
        w.writerows(pp_tests)

    # ---- embedding components vs OOD metrics (descriptive, whole dataset)
    emb = np.load(EMBED_DIR / "codebert_frozen.npy")
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(emb)
    Z = pca.transform(emb)
    var = pca.explained_variance_
    rho_full = spearmanr(np.hstack([Z, X]), axis=0).statistic
    rho = rho_full[:PCA_DIM, PCA_DIM:]
    Xl = signed_log1p(X)
    pc_r2 = np.array([LinearRegression().fit(Xl, Z[:, i]).score(Xl, Z[:, i]) for i in range(PCA_DIM)])
    metric_r2 = np.array([LinearRegression().fit(Z, Xl[:, j]).score(Z, Xl[:, j])
                          for j in range(X.shape[1])])
    rho_len = np.array([spearmanr(words, X[:, j]).statistic for j in range(X.shape[1])])
    rho_len_pc = np.array([spearmanr(words, Z[:, i]).statistic for i in range(PCA_DIM)])
    with (RESULTS / "embedding_metric_correlation.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["component", "explained_variance_ratio", *metric_names])
        for i in range(PCA_DIM):
            w.writerow([f"PC{i + 1}", f"{pca.explained_variance_ratio_[i]:.5f}",
                        *[f"{v:.4f}" for v in rho[i]]])
    with (RESULTS / "pc_r2.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["component", "explained_variance_ratio", "r2_from_metrics", "max_abs_spearman",
                    "most_correlated_metric", "spearman_with_word_count"])
        for i in range(PCA_DIM):
            j = int(np.nanargmax(np.abs(rho[i])))
            w.writerow([f"PC{i + 1}", f"{pca.explained_variance_ratio_[i]:.5f}", f"{pc_r2[i]:.4f}",
                        f"{abs(rho[i, j]):.4f}", metric_names[j], f"{rho_len_pc[i]:.4f}"])
    with (RESULTS / "metric_r2_from_text.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "r2_from_64_pcs", "spearman_with_word_count", "spearman_with_label"])
        for j, name in enumerate(metric_names):
            w.writerow([name, f"{metric_r2[j]:.4f}", f"{rho_len[j]:.4f}",
                        f"{spearmanr(X[:, j], y).statistic:.4f}"])

    plot_scores(fm, configs, FIGURES / "scores_by_config.png")
    plot_heatmap(rho, metric_names, 16, FIGURES / "pc_metric_spearman.png")
    plot_r2(pc_r2, var, FIGURES / "pc_r2_from_metrics.png")
    plot_lengths(words, y, FIGURES / "text_length_by_label.png")

    write_markdown(summary, tests, pp_tests, fm, all_folds, pca, pc_r2, var, rho, metric_r2,
                   rho_len, metric_names, words, y)
    print((RESULTS / "results.md").read_text(encoding="utf8"))


def write_markdown(summary, tests, pp_tests, fm, all_folds, pca, pc_r2, var, rho, metric_r2,
                   rho_len, metric_names, words, y):
    L = ["# Results", "",
         "Generated by `scripts/analyze.py`. Scores are means ± standard deviation over held-out "
         "folds of the 10-fold cross-project split (`results/project_folds.csv`). F1 is for the "
         "defective class. F1 and MCC use the threshold chosen inside the training projects.", ""]

    def table(rows, title):
        L.extend([f"## {title}", "",
                  "| Exp. | Configuration | Folds | ROC AUC | F1 | MCC | F1 @0.5 | MCC @0.5 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"])
        for r in rows:
            L.append(f"| {r['experiment'] or '–'} | {r['label']} | {r['folds']} | "
                     f"{fmt(r['auc_mean'])} ± {fmt(r['auc_sd'])} | {fmt(r['f1_mean'])} ± {fmt(r['f1_sd'])} | "
                     f"{fmt(r['mcc_mean'])} ± {fmt(r['mcc_sd'])} | {fmt(r['f1_at_0.5_mean'])} | "
                     f"{fmt(r['mcc_at_0.5_mean'])} |")
        L.append("")

    table([r for r in summary if r["experiment"] in INITIAL],
          "Initial table: metrics, frozen embeddings and their combination (experiments 1–3)")
    table(summary, "Final table: all configurations")
    L.extend(["Experiment ids follow the proposal; 3b and 5b are the late-fusion checks "
              "(`scripts/late_fusion.py`); `ref` is identifier word count used directly as a score "
              "(threshold: training-fold median).", ""])

    ft_folds = sorted(fm.get("codebert-ft_text", {}))
    if ft_folds and len(ft_folds) < len(all_folds):
        sub = []
        for r in summary:
            cfg = r["config"]
            if all(k in fm[cfg] for k in ft_folds):
                row = dict(r)
                row["folds"] = len(ft_folds)
                for s in SCORES + ("f1_at_0.5", "mcc_at_0.5"):
                    v = np.array([fm[cfg][k][s] for k in ft_folds])
                    row[f"{s}_mean"], row[f"{s}_sd"] = mean_sd(v)
                sub.append(row)
        table(sub, f"Same table restricted to the fine-tuned folds {ft_folds}")

    for fam, title in (("vs_metrics", "Paired Wilcoxon signed-rank tests against metrics only"),
                       ("ft_vs_frozen", "Paired Wilcoxon signed-rank tests: fine-tuned vs frozen"),
                       ("vs_length", "Is the text signal more than identifier length? Paired tests "
                                     "against the word-count score and the length-removed variant")):
        rows = [t for t in tests if t["family"] == fam]
        if not rows:
            continue
        L.extend([f"## {title}", "",
                  "Two-sided tests over matching held-out folds. Δ is candidate minus reference "
                  "(mean over folds); W/L counts folds where the candidate is better/worse; "
                  "p_Holm is Holm-adjusted within this table for each score; r is the matched-pairs "
                  "rank-biserial correlation.", "",
                  "| Candidate | Reference | Folds | ΔAUC | W/L | p (p_Holm) | r | ΔF1 | W/L | p (p_Holm) | ΔMCC | W/L | p (p_Holm) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for t in rows:
            cells = []
            for s in SCORES:
                cells.append(f"{t[f'{s}_mean_diff']:+.3f} | {t[f'{s}_wins']}/{t[f'{s}_losses']} | "
                             f"{fmt_p(t[f'{s}_p'])} ({fmt_p(t[f'{s}_p_holm'])})"
                             + (f" | {fmt(t['auc_rank_biserial'], 2)}" if s == "auc" else ""))
            L.append(f"| {LABELS[t['candidate']]} | {LABELS[t['reference']]} | {t['n_folds']} | "
                     + " | ".join(cells) + " |")
        L.append("")

    if pp_tests:
        L.extend(["## Supplementary: the same comparisons over the 36 projects", "",
                  "Per-project scores are computed from the saved held-out predictions (each project "
                  "is scored by the model trained without its fold). Projects whose test rows have a "
                  "single class are skipped for AUC. Unadjusted two-sided Wilcoxon p-values.", "",
                  "| Candidate | Reference | ΔAUC median (W/L, p) | ΔF1 median (W/L, p) | ΔMCC median (W/L, p) |",
                  "| --- | --- | --- | --- | --- |"])
        for t in pp_tests:
            cells = [f"{t[f'{s}_median_diff']:+.3f} ({t[f'{s}_wins']}/{t[f'{s}_losses']}, {fmt_p(t[f'{s}_p'])})"
                     for s in SCORES]
            L.append(f"| {LABELS[t['candidate']]} | {LABELS[t['reference']]} | " + " | ".join(cells) + " |")
        L.append("")

    # ---- per-fold AUC for the main configurations
    main_cfgs = [c for c in ("et_metrics", "et_text_frozen", "et_both_frozen", "codebert-ft_text",
                             "et_both_ft", "et_latefusion_ft", "mlp_metrics", "mlp_both_frozen")
                 if c in fm]
    L.extend(["## ROC AUC per held-out fold", "",
              "| Fold | Test rows | Defective | " + " | ".join(LABELS[c] for c in main_cfgs) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in main_cfgs) + " |"])
    for k in all_folds:
        ref = fm["et_metrics"][k]
        L.append(f"| {k} | {ref['n_test']:,} | {ref['pos_rate']:.1%} | "
                 + " | ".join(fmt(fm[c][k]["auc"]) if k in fm[c] else "–" for c in main_cfgs) + " |")
    L.append("")

    # ---- fine-tuning diagnostics
    logs = sorted((RESULTS / "finetune_log").glob("fold*.json"))
    if logs:
        L.extend(["## Fine-tuning diagnostics", "",
                  "ROC AUC of the fine-tuned head on its own fine-tuning rows (in-sample), on the "
                  "held-out validation projects of the training side, and on the test fold.", "",
                  "| Fold | Fine-tuning rows | Validation rows | Val. AUC after epoch 1 / 2 | "
                  "In-sample AUC | Validation AUC | Test AUC | Minutes |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"])
        for p in sorted(logs, key=lambda p: int(p.stem[4:])):
            d = json.loads(p.read_text(encoding="utf8"))
            ep = " / ".join(fmt(e["val_auc"]) for e in d["epochs"])
            L.append(f"| {d['fold']} | {d['fit_rows']:,} | {d['val_rows']:,} | {ep} | "
                     f"{fmt(d['fit_auc_in_sample'])} | {fmt(d['val_auc'])} | {fmt(d['test']['auc'])} | "
                     f"{d['seconds'] / 60:.1f} |")
        L.append("")

    # ---- hyperparameter choices and the untuned first pass
    sel_path = RESULTS / "model_selection.csv"
    if sel_path.exists():
        with sel_path.open(encoding="utf8", newline="") as f:
            sel = list(csv.DictReader(f))
        latest = {(r["config"], r["fold"]): r["chosen"] for r in sel}
        counts = defaultdict(lambda: defaultdict(int))
        for (cfg, _), c in latest.items():
            counts[cfg][c] += 1
        L.extend(["## Hyperparameters chosen inside the training projects", "",
                  "Times each grid value won the inner grouped 3-fold CV (mean ROC AUC) over the "
                  "10 outer folds. ET: `min_samples_leaf`; MLP: training epochs.", "",
                  "| Configuration | Choices |", "| --- | --- |"])
        for cfg in [c for c in ORDER if c in counts]:
            L.append(f"| {LABELS[cfg]} | " + ", ".join(f"{c} ×{n}" for c, n in sorted(counts[cfg].items()))
                     + " |")
        L.append("")
    untuned_path = RESULTS / "untuned" / "fold_metrics.csv"
    if untuned_path.exists():
        with untuned_path.open(encoding="utf8", newline="") as f:
            un = defaultdict(dict)
            for r in csv.DictReader(f):
                un[r["config"]][int(r["fold"])] = {s: float(r[s]) for s in SCORES}
        L.extend(["## Sensitivity: first pass with fixed hyperparameters", "",
                  "Before the grid was added, every model was run once with fixed settings (ET "
                  "`min_samples_leaf=3`; MLP 30 epochs with cosine decay) and with inner threshold "
                  "splits by project rather than by evaluation group. Same outer folds. Means over "
                  "the 10 folds (`results/untuned/fold_metrics.csv`):", "",
                  "| Configuration | AUC fixed → tuned | F1 fixed → tuned | MCC fixed → tuned |",
                  "| --- | --- | --- | --- |"])
        for cfg in [c for c in ORDER if c in un and c in fm]:
            cells = [f"{np.mean([v[s] for v in un[cfg].values()]):.3f} → "
                     f"{np.mean([v[s] for v in fm[cfg].values()]):.3f}" for s in SCORES]
            L.append(f"| {LABELS[cfg]} | " + " | ".join(cells) + " |")
        L.append("")

    share = float((pc_r2 * var).sum() / var.sum())
    top_pc = np.argsort(-pc_r2)[:5]
    top_metric = np.argsort(-metric_r2)[:8]
    low_metric = np.argsort(metric_r2)[:5]
    L.extend(["## Embedding components vs OOD metrics", "",
              f"PCA to {PCA_DIM} components of the frozen embeddings (fitted on all classes, for "
              f"description only) keeps {pca.explained_variance_ratio_.sum():.1%} of their variance. "
              f"Linear regressions on signed-log metrics explain a variance-weighted "
              f"{share:.1%} of these components (median R² per component "
              f"{np.median(pc_r2):.2f}). Components best explained by metrics: "
              + ", ".join(f"PC{i + 1} (R² {pc_r2[i]:.2f})" for i in top_pc) + ".", "",
              "Metrics best reconstructed from the 64 components: "
              + ", ".join(f"{metric_names[j]} ({metric_r2[j]:.2f})" for j in top_metric)
              + ". Least: " + ", ".join(f"{metric_names[j]} ({metric_r2[j]:.2f})" for j in low_metric) + ".",
              "", f"Largest absolute Spearman correlation between any component and any metric: "
              f"{np.nanmax(np.abs(rho)):.2f}; median over components of their largest one: "
              f"{np.median(np.nanmax(np.abs(rho), axis=1)):.2f}.", "",
              f"Identifier word count correlates with size metrics (largest |ρ| "
              f"{np.nanmax(np.abs(rho_len)):.2f}, with {metric_names[int(np.nanargmax(np.abs(rho_len)))]}). "
              f"Median words: {np.median(words[y == 0]):.0f} for clean and {np.median(words[y == 1]):.0f} "
              "for defective classes.", "",
              "Figures: `figures/scores_by_config.png`, `figures/pc_metric_spearman.png`, "
              "`figures/pc_r2_from_metrics.png`, `figures/text_length_by_label.png`.", ""])
    (RESULTS / "results.md").write_text("\n".join(L), encoding="utf8")


if __name__ == "__main__":
    main()
