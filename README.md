# Predicting Knee Osteoarthritis Progression

[![tests](https://github.com/devangnadiyana/Machine_learning_algorithms_for_ostereoarthritis/actions/workflows/ci.yml/badge.svg)](https://github.com/devangnadiyana/Machine_learning_algorithms_for_ostereoarthritis/actions/workflows/ci.yml)

**MSc Computer Science dissertation, Newcastle University, 2026: *Comparison of classification algorithms for predicting knee osteoarthritis progression*.**

Clinical trials for knee osteoarthritis need patients whose disease actually gets worse during the trial. If too many stay stable, it is hard to tell whether a treatment worked. I used machine learning on baseline data from the IMI-APPROACH cohort to predict which patients will progress. Pain progression and structural progression are separate problems. I compared four classification algorithms across six combinations of data sources, then interpreted the strongest model for each outcome.

Python, pandas, scikit-learn and SHAP.

## Headline results

Scored on held-out patients with 5-fold nested cross-validation.

| Outcome | Best configuration | F1 | AUROC | AUPRC | Precision | Recall | Balanced acc. | MCC |
|---------|-------------------|----|-------|-------|-----------|--------|---------------|-----|
| **Pain** progression | Random forest on clinical + questionnaires + X-ray | **0.695** | **0.843** | 0.762 | 0.678 | 0.721 | 0.767 | 0.529 |
| **Structural** progression | Logistic regression on clinical + biomarkers + X-ray | 0.299 | 0.555 | 0.250 | 0.238 | 0.414 | 0.547 | 0.083 |

* **Pain progression can be predicted reasonably well; structural progression mostly cannot** from these baseline features.
* **Different outcomes need different setups.** Random forest won for pain. Logistic regression won for structure in every one of the six source combinations, where the tree models often scored close to zero.
* **More data sources did not mean better predictions.** All five sources together never beat the best three-source combination.
* **The two models rely on different information:** questionnaires for pain; X-ray, biomarkers and clinical measures for structure.

## What the models rely on

**Pain.** The random forest relies mainly on questionnaire answers about pain and daily function. The KOOS standing item, the KOOS activities-of-daily-living score and the KOOS pain score are the top three in both impurity importance and SHAP. In the plot, each dot is one patient: dots to the right push the prediction towards progression. Greater difficulty with everyday activities pushes towards progression, and better KOOS summary scores push away. These measures are closely related to how pain progression is defined, which the dissertation notes as a caveat.

<p align="center"><img src="images/shap_pain.png" width="600" alt="SHAP summary plot for the pain random forest: KOOS standing, KOOS ADL and KOOS pain are the strongest features"></p>

**Structure.** The logistic regression gives the largest weights to minimum joint space width, Kellgren-Lawrence grade, urinary CTX-II (a cartilage breakdown marker), mean heart rate and thumb joint subluxation. These are weights in the model, not causes of progression.

<p align="center"><img src="images/importance_structural.png" width="560" alt="Largest absolute coefficients in the structural logistic regression, led by minimum joint space width and Kellgren-Lawrence grade"></p>

**An unexpected one: heart rate.** Mean heart rate was higher in structural progressors than in non-progressors (75.4 against 70.9 bpm, Welch's t-test p = 0.017). The partial dependence plot shows the model's predicted risk rising with heart rate (the axis is the scaled value). Heart rate was singled out after looking at the model, so this is an exploratory, post-hoc finding.

<p align="center"><img src="images/pdp_heart_rate.png" width="480" alt="Partial dependence of the structural model on scaled mean heart rate: predicted risk rises steadily"></p>

## Background: two kinds of progression

Osteoarthritis does not progress the same way for everyone. A patient's pain can get worse, the joint's structure can deteriorate, both can happen or neither. In IMI-APPROACH, pain progression is defined mainly from WOMAC and NRS pain scores. Structural progression is defined mainly from narrowing of the minimum joint space width (minJSW) over two years.

<p align="center"><img src="images/minjsw.png" width="640" alt="Where minimum joint space width is measured, and how it narrows with structural progression"></p>

## Data

**IMI-APPROACH** is a European knee osteoarthritis cohort. 297 patients enrolled and 247 completed the two-year follow-up. Progression was measured for 223 of them: 78 pain progressors (35%) and 41 structural progressors (18.4%). Patients without an outcome cannot train a supervised model, so the final dataset is these 223.

| Source | Attributes | What it describes |
|--------|-----------|-------------------|
| Clinical | 38 | Demographics and physical examination |
| Biomarkers | 16 | Biochemical markers of cartilage and bone turnover |
| X-ray | 24 | Radiographic measures of the knee |
| MRI | 133 | Magnetic resonance measures of soft tissue |
| Questionnaires | 185 | Patient-reported outcomes such as KOOS |

A sixth source, CT, was left out: 22.6% of its values were missing on average, against 3.7% or less for each of the others. The feature files and the label file write patient IDs differently, so patients are matched on the last three digits of the feature files' IDs.

**The data is not in this repository.** Access to IMI-APPROACH is controlled by the consortium. [`data/README.md`](data/README.md) lists the files the code expects and shows how to generate synthetic stand-ins.

## Method

<p align="center"><img src="images/experiment_design.png" width="760" alt="Experiment design: 24 configurations per outcome, each evaluated with 5 outer folds and tuned with 9 inner folds, followed by feature selection, missingness thresholds and the final interpreted model"></p>

* **Three attribute types, three treatments.** 66 numeric attributes: median or KNN imputation, then scaled to 0..1. 280 ordinal: most frequent value, then scaled. 50 nominal: most frequent value, then one-hot encoded. Ordinal answers stay ordinal instead of becoming floats. A 0-4 questionnaire answer averages around 1.6, a value nobody gave.
* **Nested cross-validation.** The outer loop has 5 stratified folds and measures performance on unseen patients. The inner loop has 9 stratified folds and uses a successive-halving grid search to pick the numeric imputer and the hyperparameters by F1. All preprocessing sits inside the pipeline, so it is refitted on training folds only and nothing leaks from held-out patients.
* **Four algorithms:** logistic regression (C of 0.1, 1 or 10), random forest, gradient boosting and a small neural network (MLP). Logistic regression and random forest use balanced class weights.
* **F1 is the main measure.** A model that always predicts "no progression" is right 65% of the time for pain and 81.6% for structure, so accuracy would reward doing nothing. AUROC, AUPRC, precision, recall, balanced accuracy and MCC are reported too, for comparison with other studies.
* **Six source combinations × four algorithms = 24 configurations per outcome**, 48 nested cross-validations in all. Clinical data is in every combination.

## Full results

Mean F1 over the five outer folds, standard deviation in brackets.

**Pain progression**

| Sources | Logistic regression | Random forest | Gradient boosting | MLP |
|---------|-----|-----|-----|-----|
| clinical + X-ray | 0.531 (0.053) | 0.555 (0.181) | 0.509 (0.110) | 0.524 (0.095) |
| clinical + biomarkers + X-ray | 0.517 (0.055) | 0.510 (0.157) | 0.436 (0.110) | 0.554 (0.057) |
| clinical + biomarkers + MRI | 0.405 (0.096) | 0.481 (0.122) | 0.509 (0.044) | 0.443 (0.117) |
| clinical + questionnaires + X-ray | 0.636 (0.071) | **0.695 (0.103)** | 0.672 (0.112) | 0.590 (0.098) |
| clinical + biomarkers + questionnaires | 0.636 (0.068) | 0.692 (0.116) | 0.691 (0.069) | 0.633 (0.106) |
| all five sources | 0.634 (0.082) | 0.682 (0.116) | 0.685 (0.107) | 0.568 (0.116) |

Every combination with questionnaires beat every one without. The top two differ by only 0.003, well inside their fold-to-fold variation, so the winner is numerical rather than clearly superior.

**Structural progression**

| Sources | Logistic regression | Random forest | Gradient boosting | MLP |
|---------|-----|-----|-----|-----|
| clinical + X-ray | 0.287 (0.065) | 0.036 (0.073) | 0.059 (0.073) | 0.127 (0.068) |
| clinical + biomarkers + X-ray | **0.299 (0.088)** | 0.000 (0.000) | 0.064 (0.079) | 0.173 (0.121) |
| clinical + biomarkers + MRI | 0.238 (0.112) | 0.092 (0.185) | 0.033 (0.067) | 0.147 (0.157) |
| clinical + questionnaires + X-ray | 0.183 (0.049) | 0.067 (0.082) | 0.040 (0.080) | 0.071 (0.088) |
| clinical + biomarkers + questionnaires | 0.079 (0.096) | 0.033 (0.067) | 0.064 (0.079) | 0.062 (0.075) |
| all five sources | 0.136 (0.140) | 0.040 (0.080) | 0.040 (0.080) | 0.073 (0.090) |

**Follow-up experiments on the winners**

* **Imputer:** the inner search chose median imputation for both winners. Pain: random forest, max depth 3, min leaf 5. Structure: logistic regression, C = 1.
* **Feature selection (RFECV):** pain F1 fell slightly, from 0.683 to 0.673. Structure rose from 0.226 to 0.354, but the number of features kept swung from 5 to 58 between folds. These runs are untuned, so they compare with their own baselines, not the headline scores.
* **Dropping attributes with many missing values** (thresholds of 25% and 15%) did not help. Pain F1 fell to 0.678 and 0.675. No structural attribute crossed either threshold.
* **Uncertainty:** the bootstrap 95% interval for F1 is 0.602 to 0.791 for pain and 0.221 to 0.379 for structure.
* **Different patient splits:** across five other random splits pain stayed close (mean F1 0.692, SD 0.017). Structure was less stable (mean 0.246), so its exact score should be read cautiously.

## Compared with earlier work

Other studies mostly report AUROC, so that is the measure used here. On IMI-APPROACH itself, Widera et al. (2023) reported 0.86 for pain and 0.61 for structure. Van Helvoort et al. (2023) reported 0.817 and 0.830 for pain, and 0.612 and 0.599 for structure. This project reached 0.843 and 0.555. The pattern matches, with pain far more predictable than structure, but outcome definitions and evaluation procedures differ, so the numbers are not directly comparable. The important features also agree with earlier work: questionnaire scores such as WOMAC and KOOS for pain, and minimum joint space width and other radiographic measures for structure.

## Limitations and future work

* Feature selection was tested outside the inner tuning loop. Inside it, it might have changed the chosen features, imputer or settings.
* No systematic correlation analysis: highly correlated attributes could be flagged and checked against the medical literature.
* The models were evaluated only within IMI-APPROACH. Performance on another cohort is unknown.
* Structural prediction might improve with more patients, or with measurements taken over time instead of at baseline only.

## What is in this repository

| Path | What it is |
|------|------------|
| [`OA_Dissertation_codes.py`](OA_Dissertation_codes.py) | The full analysis as run for the dissertation, in cells that VS Code can run one at a time: data checks, the 48 nested cross-validations, feature selection, missingness thresholds, the final models, SHAP and partial dependence |
| [`oa_progression/data.py`](oa_progression/data.py) | Loading the sources, matching patient IDs, column types, missingness |
| [`oa_progression/pipeline.py`](oa_progression/pipeline.py) | Preprocessing, the four algorithms, nested cross-validation, feature selection |
| [`oa_progression/synthetic.py`](oa_progression/synthetic.py) | Random data in the real files' layout, for tests and for trying the code |
| [`images/`](images) | The figures used in the dissertation |
| [`tests/`](tests) | 17 pytest tests that run on synthetic data |

The `oa_progression` package holds the same loading and pipeline code as importable functions, so the tests can check it.

## Run it

You need Python 3.12. The results above came from scikit-learn 1.5.1, which `requirements.txt` pins.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With access to the data, put the files in `data/` as [`data/README.md`](data/README.md) describes. Without it, generate synthetic data. It has the same layout, but the values are random, so the results mean nothing.

```bash
python -m oa_progression.synthetic    # only without the real data
python OA_Dissertation_codes.py
```

To go step by step instead, open `OA_Dissertation_codes.py` in VS Code with the Python and Jupyter extensions and run one cell at a time. The figures are saved as `fig_*.png` in the folder you run it from, and git ignores them.

A full run takes around an hour on a laptop. The 48 nested cross-validations took 34 minutes in the dissertation run.

## Tests

```bash
pip install -r requirements-test.txt
pytest
```

17 tests on synthetic data. They cover:

* patient ID matching, and dropping patients without labels
* the two patients without biomarkers keeping their rows
* duplicate IDs being rejected
* every column getting a type
* the missing-value filter
* preprocessing filling every gap and scaling to 0..1
* unseen categories not crashing
* preprocessing being refitted inside every fold
* the nested cross-validation being reproducible
* feature selection keeping at least five features
* the bootstrap interval

GitHub Actions runs them on every push and checks that the analysis script compiles.

## History

* **Summer 2026:** written as a Jupyter notebook for the dissertation.
* **After submission:**
  * The notebook became `OA_Dissertation_codes.py`: the same code and comments, split into VS Code cells, with the data folder read from `OA_DATA_DIR`.
  * The data loading and pipeline were also written as the `oa_progression` package so they can be tested. A side-by-side run on synthetic data confirmed the package gives exactly the same results as the dissertation code for all four algorithms.
  * Added the synthetic data generator, tests and CI.

## References

* Widera P. et al. (2023). Development and validation of a machine learning-supported strategy of patient selection for osteoarthritis clinical trials: the IMI-APPROACH study. *Osteoarthritis and Cartilage Open* 5(4), 100406. [doi:10.1016/j.ocarto.2023.100406](https://doi.org/10.1016/j.ocarto.2023.100406)
* Widera P. et al. (2020). Multi-classifier prediction of knee osteoarthritis progression from incomplete imbalanced longitudinal data. *Scientific Reports* 10, 8427. [doi:10.1038/s41598-020-64643-8](https://doi.org/10.1038/s41598-020-64643-8)
* van Helvoort E. M. et al. (2023). Predicted and actual 2-year structural and pain progression in the IMI-APPROACH knee osteoarthritis cohort. *Rheumatology* 62(1).
