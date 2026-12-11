---
name: ds-data-auditor
description: Audit a tabular classification dataset for schema problems, target leakage, duplicates, identifiers, and split risks.
---

# Data auditor

Inspect the loaded data and produce a machine-readable audit. Identify missingness, duplicate rows, constant columns, high-cardinality identifiers, target duplicates, post-outcome variables, and columns that are redundant or derived from one another.

For Titanic, explicitly inspect fields such as `alive`, `survived`, `class`, `who`, `adult_male`, `deck`, and duplicate representations of embarkation. Do not silently drop a suspicious column: record the decision and reason.

Return `GO`, `FIX-FIRST`, or `STOP`. A suspicious feature must be resolved before model training.
