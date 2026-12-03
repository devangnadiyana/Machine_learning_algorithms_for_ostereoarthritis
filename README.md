# Predicting Knee Osteoarthritis Progression

[![tests](https://github.com/devangnadiyana/Machine_learning_algorithms_for_ostereoarthritis/actions/workflows/ci.yml/badge.svg)](https://github.com/devangnadiyana/Machine_learning_algorithms_for_ostereoarthritis/actions/workflows/ci.yml)

My MSc Computer Science dissertation at Newcastle University (2026). Clinical trials for knee osteoarthritis need patients whose disease will actually get worse during the trial. This project uses machine learning on baseline data from the IMI APPROACH cohort to predict which patients will progress, in pain and in joint structure, to help choose trial patients.

Python, pandas, scikit-learn and SHAP.

## Results

From the dissertation run, scored on held-out patients with 5-fold nested cross-validation.

| Outcome | Best model | Data sources | F1 | AUROC | Recall | Precision |
|---------|-----------|--------------|----|-------|--------|-----------|
| Pain progression | Random forest | clinical + questionnaires + X-ray | **0.695** | **0.843** | 0.721 | 0.678 |
| Structural progression | Logistic regression | clinical + biomarkers + X-ray | 0.299 | 0.555 | 0.414 | 0.238 |

* **Pain progression is predictable.** The bootstrap 95% interval for F1 is 0.60 to 0.79. Across five different random splits the F1 varies by only 0.017 (one standard deviation).
* **Structural progression is barely better than chance** with these baseline features (AUROC 0.555, MCC 0.08). Feature selection raises its F1 to 0.354, but the model stays weak.
* **What drives the pain model.** SHAP puts KOOS questionnaire items and baseline pain scores at the top, with almost all of the signal. The dissertation flags a caveat: the pain-progression label is defined partly from these same pain scores, so some of that signal is built into the label.
* **An unexpected finding.** Mean heart rate stood out in the structural model: progressors averaged 75.4 bpm against 70.9 for non-progressors (Welch t-test, p = 0.017). That is an association, not evidence of cause.

## Data

**IMI APPROACH** is a European research cohort of 297 patients with knee osteoarthritis. 223 of them have progression labels. Five sources are merged into 396 attributes: clinical examination, biomarkers, X-ray, MRI and questionnaires. A sixth source, CT, is left out because about a quarter of it is missing.

The feature files and the label file write patient IDs differently, so patients are matched on the last three digits of the feature files' IDs (see `oa_progression/data.py`).

**The data is not in this repository.** Access is controlled by the consortium. [`data/README.md`](data/README.md) lists the files the code expects. All the numbers in this README and in the notebook are aggregate results. Figures are not stored, because some of them plot individual patients.

## Method

```mermaid
flowchart LR
    sources["5 sources<br/>396 attributes"] --> match["Match patient IDs<br/>keep the 223 labelled"]
    match --> outer{{"Outer loop<br/>5 stratified folds"}}
    outer -- "training folds" --> inner["Inner loop: 9 stratified folds<br/>successive-halving grid search on F1<br/>picks imputer and hyperparameters"]
    inner --> refit["Refit the best pipeline<br/>preprocessing + model"]
    refit -- "held-out fold" --> score["Precision, recall, F1, AUROC,<br/>average precision, balanced accuracy, MCC"]
```

* **Preprocessing by column type.** Numeric: median or KNN imputation (the search chooses), then scaled to 0..1. Ordinal: most frequent value, then scaled. Nominal: most frequent value, then one-hot encoded.
* **No leakage from held-out patients.** Imputation, scaling, encoding and feature selection are all inside the pipeline, so they are refitted on the training folds only.
* **Four model families:** logistic regression, random forest, gradient boosting and a small neural network (MLP). Logistic regression and random forest use balanced class weights, because progressors are the minority (35% for pain, 18% for structure).
* **F1 selects the models**, because a missed progressor is the costly mistake. Accuracy would reward always predicting "no progression".
* **Experiments:** 6 source combinations × 4 algorithms × 2 outcomes = 48 nested cross-validations. Then on the winners: feature selection (RFECV), missing-value thresholds, median against KNN imputation, bootstrap confidence intervals, stability across splits, SHAP and a partial dependence plot.

## What is here

| Path | What it is |
|------|------------|
| [`notebooks/oa_progression.ipynb`](notebooks/oa_progression.ipynb) | The experiments, with the printed results from the dissertation run |
| [`oa_progression/data.py`](oa_progression/data.py) | Loading the sources, matching patients, column types, missingness |
| [`oa_progression/pipeline.py`](oa_progression/pipeline.py) | Preprocessing, the four models, nested cross-validation, feature selection |
| [`oa_progression/synthetic.py`](oa_progression/synthetic.py) | Random data with the real files' layout, for tests and for trying the code |
| [`tests/`](tests) | 17 pytest tests that run on synthetic data |

## Run it

You need Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

With access to the data, put the files in `data/` as listed in [`data/README.md`](data/README.md). Without it, write synthetic data instead:

```bash
python -m oa_progression.synthetic
```

Then open the notebook:

```bash
jupyter lab notebooks/oa_progression.ipynb
```

A full run takes around an hour on a laptop. The 48 nested cross-validations alone took 34 minutes in the dissertation run.

## Tests

```bash
pip install -r requirements-test.txt
pytest
```

The tests use synthetic data, so they run anywhere. They cover:

* patient matching on the ID's last three digits, and patients without labels being dropped
* the two patients without biomarker results keeping their rows
* duplicate patient numbers being rejected
* every column having one of the three types
* the missing-value filter
* preprocessing filling every gap and scaling to 0..1
* unseen categories not crashing
* preprocessing sitting inside the search, so it is refitted in every fold
* the nested cross-validation reporting every metric and giving the same result twice
* feature selection keeping at least five features
* the bootstrap interval

GitHub Actions runs them on every push.

## History

* **Summer 2026:** written as a Jupyter notebook for the dissertation.
* **After submission:**
  * The data loading and the pipeline moved out of the notebook into the `oa_progression` package. A side-by-side run on synthetic data showed the package gives exactly the same results as the original notebook code for every algorithm.
  * The notebook now explains each step in text.
  * Added the synthetic data generator, tests and CI.
  * Removed figure outputs and a local file path from the notebook.
