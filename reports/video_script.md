# Explanation Video Script

## 0:00–0:30 — Problem and result

Hello. This project builds a reproducible multi-agent data-science system for Titanic survival classification. The final selected model is a random forest. It achieved 0.773 balanced accuracy and 0.838 ROC-AUC on an untouched hold-out set.

## 0:30–1:10 — Multi-agent architecture

The system separates the work into loader, splitter, auditor, EDA, feature-engineering, modeling, validation-critic, hold-out-evaluation, and reporting stages. Each stage has a skill contract and writes machine-readable evidence. The orchestrator runs them in order and stops when a gate fails.

## 1:10–2:00 — Leakage prevention

The dataset is split into 712 training rows and 179 hold-out rows using stratification and seed 42. The hold-out is unavailable during EDA decisions, feature selection, preprocessing fitting, cross-validation, and model selection. Imputation, scaling, and one-hot encoding live inside the scikit-learn pipeline, so each fold learns transformations from its training portion only.

## 2:00–2:40 — EDA and feature policy

The training data has 61.7% non-survivors and 38.3% survivors. Age and Cabin have substantial missingness. PassengerId is an identifier, while Name and Ticket are high-cardinality fields; the feature policy excludes these fields explicitly. EDA remains descriptive and does not use hold-out statistics.

## 2:40–3:25 — Modeling

The modeling agent compares a dummy prior baseline, logistic regression, and random forest using the same 5-fold stratified cross-validation procedure. The primary metric is balanced accuracy. The selected random forest had training-only cross-validation balanced accuracy of 0.792 ± 0.012, compared with 0.500 for the dummy baseline.

## 3:25–4:00 — Critic gate and final evaluation

The independent critic checked split integrity, provenance, EDA scope, the feature policy, pipeline structure, and training-only model evidence. It returned `GO`, authorizing exactly one final hold-out evaluation. The selected pipeline was then fit on training rows only and evaluated on the hold-out.

## 4:00–4:30 — Results and limitations

On the hold-out, accuracy was 0.804, balanced accuracy was 0.773, F1 was 0.715, ROC-AUC was 0.838, and PR-AUC was 0.813. The dataset is small and historical, and these results should not be interpreted as a guarantee of future performance. The repository contains the code, skills, tests, artifacts, and reproducibility instructions.
