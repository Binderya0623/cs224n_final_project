# CS224N final project · UML identifiers and defect prediction

Do pretrained embeddings of UML identifiers improve cross-project defect prediction beyond 66 object-oriented design metrics? The local proposal is DL_NLP_project_26m1num0281.pdf.

**Status: all five plan steps and all five experiments are done.** Findings and discussion are in [REPORT.md](REPORT.md). Every generated table is in [results/results.md](results/results.md).

## Findings in brief

10-fold cross-project CV over 33 project groups. Means over held-out folds:

| Configuration | ROC AUC | F1 | MCC |
| --- | --- | --- | --- |
| Extra Trees · 66 metrics (exp. 1) | 0.688 | 0.382 | 0.229 |
| MLP · 66 metrics (exp. 1) | 0.691 | 0.373 | 0.220 |
| Extra Trees · frozen CodeBERT text (exp. 2) | 0.671 | 0.367 | 0.211 |
| Identifier word count alone (reference) | 0.666 | 0.385 | 0.189 |
| Extra Trees · metrics + frozen text (exp. 3) | 0.688 | 0.387 | 0.228 |
| CodeBERT fine-tuned head · text (exp. 4) | 0.637 | 0.338 | 0.139 |
| Extra Trees · metrics + fine-tuned text (exp. 5) | 0.669 | 0.358 | 0.188 |
| MLP metrics ⊕ MLP frozen text, late fusion (best AUC) | 0.694 | 0.381 | 0.206 |

- Identifier text predicts defects on its own, but mostly through its length, which mirrors class size.
- Added to the metrics, it does not help: no configuration beats metrics alone in a paired Wilcoxon test.
- Fine-tuning over-fits the training projects (in-sample AUC 0.875 vs 0.637 on unseen projects) and is significantly worse than frozen embeddings.

## Reproduce

Use Python 3.10+ (runs used 3.11.8) and an NVIDIA GPU for CodeBERT. Versions are pinned in `requirements.txt`. Run from this directory with the Zenodo dataset ([doi:10.5281/zenodo.20507064](https://doi.org/10.5281/zenodo.20507064), `UML-Derived OOD-Metrics Defect Graph Dataset.zip`, MD5 `ad36688deec8446c9cda6adba8b1c3fe`) extracted into `UML-Derived OOD-Metrics Defect Graph Dataset/` beside the proposal.

```sh
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python scripts/prepare.py            # step 1: data/processed/{class_text,metrics,manifest}.csv
python scripts/make_folds.py         # project-overlap review + results/project_folds.csv
python scripts/embed_frozen.py       # step 2: frozen CodeBERT vectors + text analysis (18 s on an RTX 4070)
python scripts/run_models.py --encoder frozen             # step 3: experiments 1-3 (ET and MLP)
python scripts/finetune.py --folds 0 1 2 3 4 5 6 7 8 9    # step 4: experiment 4 (~5 min per fold)
python scripts/run_models.py --encoder ft --features text both   # experiment 5
python scripts/late_fusion.py        # supplementary 3b/5b
python scripts/analyze.py            # step 5: tables, Wilcoxon tests, correlations, figures
python -m unittest -v
```

`results/fold_metrics.csv` is append-only. When a configuration and fold are rerun, the analysis uses the last record. Delete the file to start clean.

## Layout

| Path | Contents |
| --- | --- |
| `scripts/prepare.py` | XMI and node exports → normalized identifier text, the 66 metrics and a manifest (unchanged from the handoff) |
| `scripts/make_folds.py` | Qualified-name overlap between projects, group merging, deterministic 10-fold split |
| `scripts/common.py` | Paths, loading, group folds, metrics (AUC, F1, MCC) and MCC-maximizing thresholds |
| `scripts/embed_frozen.py` | Mean-pooled frozen CodeBERT (768-d), token-length and vocabulary analysis |
| `scripts/run_models.py` | Extra Trees and a two-layer PyTorch MLP on metrics / text / both, with inner grouped CV for hyperparameters and thresholds |
| `scripts/finetune.py` | CodeBERT + classification head on text, class-weighted loss, 2 epochs, fold-specific 64-d PCA of the fine-tuned vectors |
| `scripts/late_fusion.py` | Probability averaging of separately trained metrics and text models (supplementary check) |
| `scripts/analyze.py` | Summary tables, paired Wilcoxon tests (folds and projects), embedding–metric correlations, figures |
| `results/` | Small, versioned outputs: folds, per-fold scores, tests, correlations, figures, fine-tuning logs |
| `data/processed/`, `artifacts/` | Large regenerated files (ignored by git): processed tables, embeddings, predictions, logs |

## Data decisions and checks (step 1)

- The 71 node exports include Lucene 2.4 in both BugPrediction and PROMISE. The script checks that all node fields except generated ID and Package are equal, including row multiplicities. It keeps PROMISE alongside the older Lucene releases and excludes 670 duplicate labeled records, including 63 positives.
- Across the retained 70 diagrams, 40,484 unlabeled rows (label -1) are excluded. The 65,278 labeled records comprise 59,246 classes and 6,032 interfaces, with 15,824 positives. Keeping both types reproduces the proposal totals.
- Each node ID matches an XMI classifier in the corresponding .xml export. The two additional Camel .xmi files are unused. Names come from classifiers, attributes, operations and named non-return parameters. Nested classifiers are separate. Camel case, acronym boundaries and punctuation are split, text is lowercased, and Java keywords and literals are removed. Repetitions are preserved.
- The vocabulary contains 21,255 words. Median length is 27 words (31 CodeBERT tokens) and the maximum is 10,572 words. 485 classes (0.7%) exceed 512 tokens and are truncated from the end, which keeps the class name. Neo4j's `Return` normalizes to an empty string. Its row is kept and gets a zero embedding.

## Evaluation decisions

- **Project groups.** Eclipse SDK 2.0–3.0 shares fully qualified class names with JDT Core (73.6% of JDT Core), PDE UI (28.6%) and Equinox (24.4%). These four projects form one group, giving 33 groups. No other projects share a single class name. See `results/folds.md`.
- **Folds.** Fold 0 is the Eclipse group (27,344 rows, 29.0% defective). The other nine folds hold 4,113–4,573 rows each, with defective rates from 2.8% to 54.6%. Releases of one code base are never split across train and test.
- **Rules.** Every comparison uses identical held-out groups. PCA, scaling, hyperparameters, thresholds and fine-tuning use the training projects only, split by group. ROC AUC, defective-class F1 and MCC are recorded per fold, and all predictions are saved.
