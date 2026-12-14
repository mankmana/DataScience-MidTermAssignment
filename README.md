# Multi-Agent Data Science Midterm

This repository implements a reproducible, multi-agent data-science workflow for a binary-classification dataset. The first experiment uses the supplied Kaggle Titanic training data; Adult Income may be added as a second dataset after the initial workflow is validated.

## Project goals

- Use specialized `SKILL.md` instructions for each data-science stage.
- Keep data loading, auditing, EDA, feature engineering, modeling, validation, and reporting separate.
- Prevent leakage with an untouched stratified hold-out set and sklearn pipelines.
- Compare a dummy baseline and multiple models with multiple metrics.
- Produce reproducible code, metrics, plots, reports, and a short explanation video.

## Repository map

```text
skills/       Agent instructions and stage contracts
src/          Reusable Python implementation
data/         Raw and processed data (not committed by default)
notebooks/    Optional exploratory notebooks
artifacts/    Machine-readable outputs from pipeline runs
reports/      Human-readable reports and video materials
tests/        Automated checks
```

## Planned execution

1. Load and document the dataset.
2. Create the stratified train/test split before fitting transformations.
3. Audit schema, missingness, duplicates, identifiers, and target leakage.
4. Produce descriptive EDA without using the hold-out set for decisions.
5. Build preprocessing and models inside sklearn pipelines.
6. Compare a dummy baseline and candidate models using stratified cross-validation.
7. Run an independent validation critic.
8. Freeze the selected model and evaluate the hold-out set once.
9. Generate the final report and video script.

## Reproducibility

The pipeline will use a fixed random seed, record dataset provenance, save split metadata, and write run artifacts under `artifacts/`. Raw data should be downloaded using the documented loader rather than edited manually.

## Selected dataset

The current raw input is `data/raw/kaggle_titanic_train.csv`, supplied from Kaggle's Titanic competition. It contains the labeled `Survived` target. The loader records the source URL and SHA-256 hash in the dataset card. Kaggle marks the data as subject to competition rules, so redistribution permissions must be checked before publishing the raw CSV.

## Results and deliverables

The Titanic workflow has been executed end to end through the orchestrator. The validation critic returned `GO`, and the selected random forest was evaluated once on the untouched 179-row hold-out set.

- [Final report](./reports/final_report.md)
- [Explanation video script](./reports/video_script.md)
- [Pipeline run metadata](./artifacts/pipeline_run.json)
- [Hold-out evaluation](./artifacts/holdout_evaluation.json)
- [Stage notebooks](./notebooks/README.md)

Final hold-out metrics: accuracy `0.804`, balanced accuracy `0.773`, F1 `0.715`, ROC-AUC `0.838`, and PR-AUC `0.813`.

Public explanation-video link: to be added after recording and uploading the video.
