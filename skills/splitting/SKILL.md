---
name: ds-splitting
description: Create a reproducible stratified training and hold-out split before any learned preprocessing or model selection.
---

# Stratified splitting

Run this stage only after the data-loader stage has produced a valid dataset card. Require the recorded dataset hash and target column before splitting.

Use one fixed `random_state` and `train_test_split(..., stratify=target)` to create an 80/20 training/hold-out split. Preserve every original row exactly once and record the split positions or stable row identifiers in `artifacts/split_manifest.json`.

Do not impute, encode, scale, select features, engineer features, or tune models here. The hold-out set must not influence any decision before final evaluation.
