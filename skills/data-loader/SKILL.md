---
name: ds-data-loader
description: Load a named tabular dataset reproducibly and create a dataset card without changing observations silently.
---

# Data loader

Load the selected dataset from a documented source or a committed raw file. Record the source URL, retrieval date, version if available, row and column counts, target column, feature types, and licensing notes in `artifacts/dataset_card.json`.

Do not impute, scale, encode, drop rows, or engineer features in this stage. If the source changes or cannot be retrieved, stop and report the exact problem.
