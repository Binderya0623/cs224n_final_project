# CS224N final project · UML identifiers and defect prediction

Do pretrained embeddings of UML identifiers improve cross-project defect prediction beyond 66 object-oriented design metrics? The local proposal is DL_NLP_project_26m1num0281.pdf.

## Handoff

Data preparation is complete. No folds, embeddings or models have been created. Start by reviewing project boundaries and saving a reproducible 10-fold group split. Then run the metrics-only Extra Trees baseline.

### Reproduce locally

Use Python 3.10+ with the standard library. Tested on Python 3.13.7. Run from this directory with the supplied dataset extracted beside the proposal.

```sh
python3 scripts/prepare.py
python3 -m unittest -v
```

The first command rebuilds the three local files in data/processed. Tests include a full alignment check on those outputs.

| File | Contents |
| --- | --- |
| class_text.csv | Unique class_id, normalized text, binary label, project group, source collection, diagram release and UML type |
| metrics.csv | Same class_id order and 66 numeric features from CSM_all through CIS_all. Excludes bug counts and labels. |
| manifest.csv | Per-diagram counts of labeled, positive, unlabeled and empty-text rows |

Join on class_id. Use only the 66 metric columns and/or encoded text as model inputs. Read empty strings literally (e.g. keep_default_na=False in pandas).

### Data decisions and checks

- The 71 node exports include Lucene 2.4 in both BugPrediction and PROMISE. The script checks equality of all node fields except generated ID and Package, including row multiplicities. It keeps PROMISE alongside older Lucene releases, excluding 670 duplicate labeled records including 63 positives.
- Across the retained 70 diagrams, 40,484 unlabeled rows (label -1) are excluded. The 65,278 labeled records comprise 59,246 classes and 6,032 interfaces, with 15,824 positives. Keeping both types reproduces the proposal totals.
- Each node ID matches an XMI classifier in the corresponding .xml export. The two additional Camel .xmi files are unused. Names come from classifiers, attributes, operations and named non-return parameters. Nested classifiers are separate. Split camel case, acronym boundaries and punctuation, lowercase, then remove Java keywords and literals. Repetitions are preserved.
- The vocabulary contains 21,255 words. Median length is 27 words and maximum is 10,572. Neo4j's Return normalizes to an empty string. Keep its row and document an embedding fallback such as a zero vector. Measure CodeBERT token lengths and truncation before the full run.

### Next experiments from the proposal

1. The 36 project groups are inferred by removing version suffixes. Review related projects, especially Eclipse and JDT Core, for overlap before locking folds. Eclipse alone has 24,009 rows. Report fold sizes and positive rates. Never split releases of one project across train and test.
2. Use identical held-out groups for every comparison. Record ROC AUC, positive-class F1 and MCC per fold and save predictions. Choose thresholds and tune only within training projects.
3. Cache frozen CodeBERT mean-pooled vectors (768 dimensions) by class_id, masking padding. Fit PCA to 64 dimensions only on each training fold. Compare metrics, text and their concatenation with Extra Trees and a two-layer PyTorch MLP. Fit scaling inside folds.
4. Fine-tune CodeBERT for 2–3 epochs with training-class weights, on a documented subset of folds if needed. Compare text alone and combined features against frozen variants. Keep fine-tuned representations fold-specific.
5. Compare against metrics alone using paired Wilcoxon tests on matching folds and examine embedding–metric correlations. Document limitations of the grouped evaluation.
