---
name: ds-data-loader
description: Load a named tabular dataset reproducibly and create a dataset card without changing observations silently.
---

# Data loader

Load the selected dataset from a documented source or a committed raw file. Record the source URL, retrieval date, version if available, row and column counts, target column, feature types, and licensing notes in `artifacts/dataset_card.json`.

Do not impute, scale, encode, drop rows, or engineer features in this stage. If the source changes or cannot be retrieved, stop and report the exact problem.

## Stage order and handoff

The loader is the first executable data stage. Run the stages in this order:

1. Load the raw data and write `artifacts/dataset_card.json`.
2. Create the reproducible stratified train/holdout split without preprocessing.
3. Audit the data for quality, identifiers, overlap, and target leakage.
4. Begin exploratory notebooks and modeling only after the audit is complete.

The loader must hand off the unchanged observations and the dataset card to the splitter. The splitter must hand off its manifest to the audit stage. Do not use a notebook to replace these authoritative `.py` stages; notebooks may document or visualize their results.

The dataset card and split manifest should be used to verify that later stages operate on the same dataset, target column, and row partition. Any mismatch is a fix-first condition, not a reason to continue modeling.
