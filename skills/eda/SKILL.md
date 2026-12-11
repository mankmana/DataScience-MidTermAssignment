---
name: ds-eda
description: Produce descriptive, reproducible exploratory analysis while separating observation from model-selection decisions.
---

# Exploratory analysis

Summarize distributions, missingness, class balance, group differences, and relationships relevant to the target. Save plots and a concise report under `reports/`.

Clearly label descriptive findings as exploratory. Do not use hold-out performance, test-set statistics, or test-only patterns to select features or tune models. Any decision that changes the model must be documented and made using training data only.
