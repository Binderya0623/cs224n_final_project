# Do UML identifier embeddings improve cross-project defect prediction?

CS224N final project. Proposal: `DL_NLP_project_26m1num0281.pdf`. All numbers below are produced by the scripts in `scripts/` and stored in `results/`. `results/results.md` holds the complete generated tables.

## Answer

**No.** In a 10-fold cross-project evaluation over 33 project groups, CodeBERT embeddings of class, attribute, operation and parameter names do not improve defect prediction beyond the 66 OOD design metrics.

- **Text alone does predict defects.** Frozen CodeBERT text with Extra Trees reaches ROC AUC 0.671 against 0.688 for metrics, and the gap is not significant. But simply counting a class's identifier words scores 0.666, and most of the text signal is that length.
- **Adding frozen text to the metrics changes nothing.** The change is ΔAUC −0.000 for Extra Trees and −0.017 for the MLP. Late fusion gives +0.001 / +0.002. None of these are significant.
- **Fine-tuning CodeBERT makes things worse.** Its training-set AUC (0.87) does not carry over to unseen projects (0.64), and it loses to frozen embeddings in 8 of 10 folds.
- **No combined configuration significantly beats metrics alone.** The best mean AUC is 0.694, from averaging the MLP-on-metrics and MLP-on-frozen-text probabilities (+0.002 over metrics, p = 0.70). The best mean MCC is metrics-only Extra Trees, at 0.229.

| Exp. | Features | Encoder | Proposal question | Best result (AUC / F1 / MCC) | Answer |
| --- | --- | --- | --- | --- | --- |
| 1 | 66 OOD metrics | – | baseline | ET 0.688 / 0.382 / 0.229 · MLP 0.691 / 0.373 / 0.220 | – |
| 2 | identifier embedding | CodeBERT, frozen | Can it predict defects alone? | ET 0.671 / 0.367 / 0.211 | Yes, close to metrics (ΔAUC −0.016, p = 0.23), but no better than identifier word count (0.666, p = 0.77) |
| 3 | metrics + text | CodeBERT, frozen | Does it add to metrics? | ET 0.688 / 0.387 / 0.228 | No: ΔAUC −0.000 (p = 1.00), ΔMCC −0.001 |
| 4 | identifier text | CodeBERT, fine-tuned | Is fine-tuning better? | head 0.637 / 0.338 / 0.139 | No, worse than frozen (ΔAUC −0.035, better in only 2 of 10 folds, p = 0.010; ΔMCC −0.072, Holm p = 0.016) |
| 5 | metrics + fine-tuned embedding | CodeBERT, fine-tuned | Best combined configuration | ET 0.669 / 0.358 / 0.188 | Below metrics alone; the best combination overall uses frozen text (late fusion, AUC 0.694) and does not differ from metrics |

![Scores per configuration](results/figures/scores_by_config.png)

## 1. Data and identifier text (plan step 1)

| Item | Value |
| --- | --- |
| Source | *Graph dataset of OOD metrics from UML class diagrams*, Zenodo, doi:10.5281/zenodo.20507064 (CC BY 4.0), file `UML-Derived OOD-Metrics Defect Graph Dataset.zip`, MD5 `ad36688deec8446c9cda6adba8b1c3fe` |
| Diagrams | 70 retained of 71 exports (BugPrediction's Lucene 2.4 duplicates PROMISE's and is dropped after an exact-content check) |
| Projects | 36 (diagram names without version suffix) |
| Labeled classes | 65,278 (59,246 classes and 6,032 interfaces). 15,824 are defective (24.2%). 40,484 unlabeled rows are excluded. |
| Baseline features | 66 OOD metrics from `CSM_all` to `CIS_all`: size, getters/setters, inheritance, MOOD factors, the coupling families MOA/EC_Attr/MOS/Ec_par/CBO/MRM, MAM/MAT and CIS. Bug counts and labels are excluded. |
| Text | For each class, the names of the classifier, its attributes, its operations and its named non-return parameters, read from the XMI export. Names are split at camelCase, acronym and punctuation boundaries, lowercased, and Java keywords and literals are removed. |

`scripts/prepare.py` writes `data/processed/class_text.csv` (`class_id, text, label, project, source, diagram, type`), the aligned `metrics.csv` and `manifest.csv`. The totals match the proposal exactly (70 diagrams, 65,278 classes, 15,824 defective).

## 2. Evaluation protocol

**Project boundaries.** Fully qualified class names (from `LongName`) were compared across all 36 projects (`scripts/make_folds.py`, `results/group_overlap.csv`). Only three pairs share any names. In each case the Eclipse SDK releases 2.0–3.0 contain earlier versions of a later stand-alone release:

| Pair | Shared qualified names | Share of the smaller project |
| --- | --- | --- |
| eclipse / eclipse_jdt_core | 1,121 | 73.6% |
| eclipse / pde_ui | 426 | 28.6% |
| eclipse / equinox | 78 | 24.4% |

These four projects form one evaluation group, so there are 33 groups. Releases of one code base are therefore never on both sides of a split.

**Folds.** Groups are assigned greedily (largest first, each to the fold with the fewest rows), which gives a deterministic 10-fold cross-project split (`results/project_folds.csv`):

| Fold | Rows | Defective rate | Projects |
| --- | --- | --- | --- |
| 0 | 27,344 | 29.0% | eclipse, eclipse_jdt_core, equinox, pde_ui |
| 1 | 4,573 | 12.5% | elasticsearch |
| 2 | 4,113 | 2.8% | ckjm, neo4j, oryx |
| 3 | 4,153 | 54.6% | android-universal-image-loader, apache (Commons), velocity, xalan |
| 4 | 4,188 | 20.9% | antlr4, camel, lucene |
| 5 | 4,181 | 9.7% | hazelcast, ivy, mct |
| 6 | 4,229 | 18.0% | broadleafcommerce, jedit, junit, synapse |
| 7 | 4,195 | 32.9% | argouml, log4j, netty, poi |
| 8 | 4,155 | 13.7% | mapdb, mylyn, orientdb, pbeans, titan |
| 9 | 4,147 | 22.9% | ant, ceylon-ide-eclipse, forrest, mcmmo, xerces |

The Eclipse group cannot be split, so fold 0 holds 42% of all rows. When it is held out, models train on only 37,934 rows.

**Rules followed by every comparison.**

- Every configuration is scored on the same held-out groups.
- Anything learned from data is fitted on the training projects only: PCA (768→64), scaling, hyperparameters, thresholds and fine-tuning.
- Hyperparameters come from a small grid (ET `min_samples_leaf` ∈ {1, 5, 20}; MLP 3, 10 or 30 epochs). The value with the best mean ROC AUC in a 3-fold grouped split of the training projects is kept.
- The decision threshold maximizes MCC on that split's out-of-fold predictions. For the fine-tuned head, it is chosen on validation groups held out from fine-tuning instead.
- Scores are ROC AUC, F1 of the defective class and MCC per held-out fold. Predictions are saved in `artifacts/predictions/`.
- Fine-tuned representations are fold-specific.

**Models.**

- *Extra Trees*: 500 trees, `max_features="sqrt"`, `class_weight="balanced_subsample"`.
- *Two-layer MLP* (PyTorch): input → 256 ReLU units (dropout 0.2) → 1 logit. Trained with AdamW (lr 1e-3, weight decay 1e-4), batch 512 and class-weighted BCE. Metric inputs get a signed log1p transform, then standardization.
- *Frozen CodeBERT* (`microsoft/codebert-base`): the last hidden layer is mean-pooled over non-padding tokens to 768 dimensions. Inputs are truncated to 512 tokens. The one empty text gets a zero vector.
- *Fine-tuned CodeBERT*: the same encoder and pooling plus a RoBERTa-style head (768→768 tanh→2). Trained for 2 epochs with class-weighted cross-entropy, AdamW (lr 2e-5, weight decay 0.01), 6% linear warm-up then linear decay, batches of 32 length-bucketed sequences and bf16 autocast. About 10% of the training rows, as whole groups, are held out as validation. All 10 folds were fine-tuned.

**Statistics.** Each configuration is compared with metrics only, using the same classifier, by a two-sided paired Wilcoxon signed-rank test over the 10 folds. Holm adjustment is applied within each table and score, and the matched-pairs rank-biserial correlation is reported. With 10 pairs the smallest attainable two-sided p is 0.002. A supplementary test pairs the 36 projects instead of the folds.

## 3. Identifier text and frozen embeddings (plan step 2)

From `results/text_analysis.md`:

| Statistic | Value |
| --- | --- |
| Vocabulary | 21,255 words (4,263 seen once); 3.35 M words in total |
| Words per class | median 27, mean 51.3, p95 164, max 10,572 |
| Median words, clean vs defective | 23 vs 46 |
| CodeBERT tokens per class | median 31, p95 180, p99 442, max 12,621 (1.14 BPE tokens per word) |
| Truncated at 512 tokens | 485 classes (0.7%); 7.0% of all tokens |
| Most frequent words | get, set, name, f, type, id, is, value, to, create, node, index, key, element, file, string, … |

Defective classes have twice as many identifier words as clean ones. Text length is therefore a size signal; section 6 examines it. Encoding all 65,278 classes with frozen CodeBERT took 18 s on an RTX 4070 (fp16 autocast, length-sorted batches). The proposal had budgeted about one GPU hour. The vectors are in `artifacts/embeddings/codebert_frozen.npy`.

![Identifier text length by label](results/figures/text_length_by_label.png)

## 4. Initial results: metrics, frozen text, both (plan step 3)

Means ± SD over the 10 held-out folds (F1 and MCC at the threshold chosen inside the training projects):

| Exp. | Configuration | ROC AUC | F1 | MCC |
| --- | --- | --- | --- | --- |
| ref | Identifier word count, used directly as a score | 0.666 ± 0.063 | 0.385 ± 0.161 | 0.189 ± 0.080 |
| 1 | ET · metrics | 0.688 ± 0.062 | 0.382 ± 0.120 | **0.229** ± 0.077 |
| 1 | MLP · metrics | **0.691** ± 0.052 | 0.373 ± 0.121 | 0.220 ± 0.074 |
| 2 | ET · frozen text | 0.671 ± 0.055 | 0.367 ± 0.112 | 0.211 ± 0.068 |
| 2 | MLP · frozen text | 0.664 ± 0.051 | 0.332 ± 0.113 | 0.185 ± 0.057 |
| 3 | ET · metrics + frozen text | 0.688 ± 0.059 | **0.387** ± 0.127 | 0.228 ± 0.079 |
| 3 | MLP · metrics + frozen text | 0.674 ± 0.046 | 0.344 ± 0.125 | 0.183 ± 0.051 |

The spread across folds (SD ≈ 0.05–0.06 AUC) is roughly three times any difference between configurations. Fold-level AUCs range from 0.57 (fold 2: 2.8% defective, mostly neo4j) to 0.75. Adding 64 text dimensions does not change Extra Trees. It slightly harms the MLP, whose inner CV picked 3 epochs in 9 of 10 folds, a sign that longer training over-fits the training projects.

## 5. Fine-tuning (plan step 4)

All 10 folds were fine-tuned. Each took 4–5 minutes on the RTX 4070, so no fold subset was needed.

| Text-only configuration | ROC AUC | F1 | MCC |
| --- | --- | --- | --- |
| ET · frozen text | **0.671** | **0.367** | **0.211** |
| MLP · frozen text | 0.664 | 0.332 | 0.185 |
| CodeBERT fine-tuned with classification head | 0.637 | 0.338 | 0.139 |
| ET · fine-tuned embedding (fold-specific PCA 64) | 0.641 | 0.319 | 0.150 |
| MLP · fine-tuned embedding | 0.631 | 0.304 | 0.141 |

Fine-tuning is worse with every classifier. The head loses to frozen-text ET in 8 of 10 folds (ΔAUC −0.035, p = 0.010; ΔMCC −0.072 with 9 losses, Holm p = 0.016). `results/finetune_log/fold*.json` shows why. The fine-tuned head ranks its own training classes well, with in-sample AUC 0.86–0.90 (mean 0.875). On held-out validation projects from the training side it drops to 0.59–0.75 (mean 0.676), and on the test fold to 0.56–0.72 (mean 0.637). Validation AUC fell from epoch 1 to epoch 2 in 6 of 10 folds. Fine-tuning learns which project-specific identifiers co-occur with defects in the training projects, and those words do not recur in unseen projects.

## 6. Combined features (experiment 5) and the final table (plan step 5)

In experiment 5 each fold's fine-tuned encoder re-embeds all classes, and a 64-d PCA is fitted on the training rows. Its training rows are therefore embedded by a model that has seen their labels. They look more separable than test rows, which can make a downstream classifier over-trust text. Late fusion (3b/5b, `scripts/late_fusion.py`) avoids this by averaging the probabilities of separately trained metric and text models. Its threshold is chosen on the validation groups held out from fine-tuning.

| Exp. | Configuration | ROC AUC | F1 | MCC | vs metrics only (same classifier): ΔAUC, W/L, p |
| --- | --- | --- | --- | --- | --- |
| 1 | ET · metrics | 0.688 | 0.382 | **0.229** | – |
| 1 | MLP · metrics | 0.691 | 0.373 | 0.220 | – |
| 3 | ET · metrics + frozen text | 0.688 | 0.387 | 0.228 | −0.000, 5/5, 1.000 |
| 3 | MLP · metrics + frozen text | 0.674 | 0.344 | 0.183 | −0.017, 3/7, 0.049 (Holm 0.49) |
| 3b | ET metrics ⊕ ET frozen text (late fusion) | 0.689 | **0.394** | 0.225 | +0.001, 6/4, 1.000 |
| 3b | MLP metrics ⊕ MLP frozen text (late fusion) | **0.694** | 0.381 | 0.206 | +0.002, 5/5, 0.695 |
| 5 | ET · metrics + fine-tuned text | 0.669 | 0.358 | 0.188 | −0.018, 3/7, 0.160 |
| 5 | MLP · metrics + fine-tuned text | 0.635 | 0.305 | 0.136 | −0.056, 0/10, 0.002 (Holm 0.031) |
| 5b | ET metrics ⊕ fine-tuned head (late fusion) | 0.673 | 0.363 | 0.187 | −0.015, 2/8, 0.131 |
| 5b | MLP metrics ⊕ fine-tuned head (late fusion) | 0.680 | 0.352 | 0.181 | −0.012, 3/7, 0.160 |

Late fusion confirms the experiment-5 conclusion, so it is not an artefact of in-sample embeddings: fine-tuned text pulls the metrics model down, and frozen text leaves it where it was. The complete final table (17 configurations, with F1/MCC at a fixed 0.5 threshold as well) is in `results/results.md`.

**Wilcoxon tests against metrics only** (`results/wilcoxon.csv`; 16 comparisons, Holm-adjusted per score):

- No configuration is better than metrics alone in AUC, F1 or MCC, even before adjustment.
- Significantly worse after adjustment are: the fine-tuned head (vs MLP metrics: AUC, MCC; vs ET metrics: MCC), fine-tuned text alone (MCC and/or F1), MLP on metrics + fine-tuned text (all three scores), and length-removed frozen text (F1, MCC).
- The same comparisons over the 36 projects instead of the 10 folds (`results/per_project_wilcoxon.csv`, unadjusted) agree. The only positive signs are small project-level AUC gains from late fusion with frozen text (median +0.007, 25/11 projects, p = 0.043 for ET; +0.014, 28/8, p < 0.001 for the MLP). They come with no MCC gain (+0.007, p = 1.00; −0.008, p = 0.23) and do not appear at fold level.

**Robustness.** A first pass with fixed hyperparameters (`results/untuned/`) gave the same ordering. There, frozen text appeared to help Extra Trees (0.675 → 0.688). That gain vanished once the metrics-only model's own `min_samples_leaf` was tuned: the gap had been an under-regularized baseline, not information in the text.

## 7. Embeddings vs OOD metrics (plan step 5)

A 64-component PCA of the frozen embeddings (fitted on all classes, for description only) keeps 84.3% of their variance. `results/pc_r2.csv` and `results/embedding_metric_correlation.csv` relate the components to the 66 metrics:

- **PC1 is length.** It carries 32.4% of the variance, correlates ρ = −0.97 with identifier word count and ρ = −0.93 with class size (CSM), and the metrics explain it linearly with R² = 0.87.
- **The other 63 components are mostly not metric information.** Their median R² from the metrics is 0.05, and the median over components of the largest |ρ| with any metric is 0.09. Overall, the metrics explain a variance-weighted 42.1% of the 64 components, most of it through PC1.
- **In the other direction, text encodes size and interface metrics but not structure.** The 64 components reconstruct CSM (R² 0.91), NM (0.80), Getters (0.76), CIS (0.67) and NA (0.61). They barely reconstruct coupling and inheritance: COF (0.04), NOC (0.08), NDC (0.09), POF (0.10), EC_Attr (0.10).
- **Without length, the remaining semantics carry little transferable signal.** Removing the length direction before PCA (supplementary 2b) drops text-only AUC from 0.671 to 0.630 (ΔMCC −0.068, 0/10 folds, Holm p = 0.010). The remaining signal is above chance but weaker, and adding it to the metrics changes AUC by −0.001.

![Spearman correlation of embedding components and metrics](results/figures/pc_metric_spearman.png)

![R² of each component from the metrics](results/figures/pc_r2_from_metrics.png)

So identifier embeddings do contain information that the design metrics lack, since most of their variance is not explained by metrics. But that extra information describes *what a project is about* (its domain vocabulary), and it does not generalize to which classes of an unseen project are defective. The part of the text that does generalize, class size, is already in the metrics.

## 8. Limitations

- **Heterogeneous projects.** Defect rates per fold range from 2.8% to 54.6%. Thresholds learned on training projects transfer poorly. For example, the fine-tuned head's validation threshold of 0.03 labels almost all of fold 3 as defective. AUC is the threshold-free view, and the conclusions hold for AUC, F1 and MCC alike.
- **Few test units.** With 10 folds the smallest two-sided Wilcoxon p is 0.002 and power is limited. The 36-project analysis is supplementary, because projects within a fold share a model. Small gains (below about 0.01 AUC) cannot be ruled out. Large ones can.
- **The Eclipse fold** holds 42% of the rows and cannot be split without leakage. When it is held out, training data shrinks to 37,934 rows.
- **Fine-tuning settings** (2 epochs, lr 2e-5, a single seed) were fixed in advance, following the proposal's 2–3 epochs. Validation AUC fell in the second epoch in 6 of 10 folds, so one epoch or stronger regularization might narrow the gap to frozen embeddings. The in-sample vs held-out gap (0.875 vs 0.676) makes a reversal to a gain over metrics unlikely.
- **Design-phase proxy.** The UML models were reverse-engineered from code, and labels come from the Unified Bug Dataset mapping. Identifiers in hand-drawn design diagrams may be sparser.
- **Single seeds** were used for the classifiers and fine-tuning. The fold-to-fold spread dominates seed noise for ET; the MLP is more sensitive.
- 485 classes (0.7%) are truncated at 512 tokens. The class name is always kept.

## 9. Files

| File | Contents |
| --- | --- |
| `results/folds.md`, `results/project_folds.csv`, `results/group_overlap.csv` | Group review and the locked split |
| `results/text_analysis.md`, `results/text_stats.json` | Step 2 text analysis |
| `results/fold_metrics.csv` | One row per configuration × fold: AUC, F1, MCC, threshold, F1/MCC at 0.5 |
| `results/model_selection.csv` | Inner-CV AUC of every grid value and the choice, per configuration × fold |
| `results/summary.csv`, `results/results.md` | Initial and final tables, tests, diagnostics |
| `results/wilcoxon.csv`, `results/per_project_wilcoxon.csv`, `results/per_project_metrics.csv` | Statistical tests |
| `results/pc_r2.csv`, `results/metric_r2_from_text.csv`, `results/embedding_metric_correlation.csv` | Embedding–metric analysis |
| `results/finetune_log/fold*.json` | Per-fold fine-tuning log: validation groups, epoch AUCs, in-sample/validation/test AUC |
| `artifacts/embeddings/` | `codebert_frozen.npy` (65,278 × 768) and fold-specific fine-tuned PCA-64 projections |
| `artifacts/predictions/` | Held-out predictions per configuration (class_id, fold, label, probability, threshold) |
