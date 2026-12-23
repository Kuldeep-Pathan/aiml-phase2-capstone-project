# Diabetes Risk Prediction and Patient Analysis

## Problem framing
| Field | Decision |
|---|---|
| **PROBLEM** | Estimate which participant records have a higher likelihood of a positive diabetes outcome. |
| **DECISION** | Help a research/screening team prioritise records for further assessment; never diagnose. |
| **USER** | A researcher or screening team reviewing risk records. |
| **TARGET** | `Outcome` (0/1), the binary label supplied with the Pima dataset. |
| **UNIT** | One participant record. |
| **METRIC** | PR-AUC (Average Precision), because the positive class is smaller and ranking positive cases matters. |
| **BASELINE** | Majority/prior-probability baseline, whose PR-AUC equals positive prevalence. |
| **GOOD ENOUGH** | PR-AUC >= **0.4500**, retained from the original project target. |
| **FAILURE** | No repeatable lift over a sensible baseline, leakage or unusable input quality. |

False negatives may miss records needing follow-up; false positives use screening resources. The score is a prioritisation aid, not a diagnosis.

## Dataset and provenance
The previous CDC BRFSS health-indicators CSV has been replaced by `pima_indians_diabetes.csv`.
- **Rows:** 768; **predictors:** 8; **target:** `Outcome`.
- **Class counts:** 500 class 0, 268 class 1 (34.9% positive).
- **Original owner:** National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK).
- **Donor:** Vincent Sigillito, Johns Hopkins Applied Physics Laboratory.
- **Date:** UCI catalogue records receipt on 9 May 1990 (repository receipt date, not verified field-collection date).
- **Cohort:** women aged 21+ of Pima Indian heritage living near Phoenix, Arizona. This narrow cohort limits generalisation.
- **Zero-coded missing values:** Glucose 5, BloodPressure 35, SkinThickness 227, Insulin 374, BMI 11. They are treated as missing and median-imputed inside each pipeline.
- **Duplicates:** no exact duplicate rows or duplicate predictor rows in the supplied CSV.

Sources: [Pima dataset metadata](https://www.openml.org/d/37) and [dataset description](https://wisostat.uni-koeln.de/fileadmin/sites/statistik/Datenportal/data_descriptions/diabetes.pdf).

## Day 1–Day 5 work
1. **Day 1:** framing, five dataset checks, target/missingness/duplicate EDA, feature-vs-target plots and trivial/one-rule baselines.
2. **Day 2:** default Logistic Regression strong baseline compared with one untuned HistGradientBoosting model. The strong baseline won on validation.
3. **Day 3:** six candidate features tested individually in CV. Two tiny positive gains were inconclusive; the rest were discarded. The old 19-field schema was explicitly re-scoped because Pima has eight predictors.
4. **Day 4:** pre-committed 20-configuration RandomizedSearchCV budget, training-only model comparison, tuning-gain-vs-noise analysis, final model selection and error analysis across all eight numeric features.
5. **Day 5:** pinned requirements, saved model, CLI inference, two-page report, four-slide presentation, clean-folder smoke test, peer-review questions and retrospective.

## Day 1–2 validation progression
| Reference | Validation PR-AUC |
|---|---:|
| Trivial prior baseline | 0.3506 |
| One rule: Glucose >= 126 | 0.5169 |
| Strong baseline: default Logistic Regression (4 features) | 0.7048 |
| Day 2 first model: default HistGradientBoosting | 0.5862 |

## Final results
The final 20% holdout was kept separate from model selection and tuning. Accuracy, Precision, Recall and F1 use a 0.50 threshold; PR-AUC and ROC-AUC use continuous scores.
| Model/reference | Holdout PR-AUC |
|---|---:|
| Trivial prior baseline | 0.3506 |
| Strong baseline: default Logistic Regression (4 features) | 0.6356 |
| **Final: tuned Logistic Regression (4 features)** | **0.6379** |
| Day 1 target | **0.4500** |

**Final metrics:** Accuracy 0.7078; Precision 0.5714; Recall 0.6667; F1 0.6154; PR-AUC **0.6379**; ROC-AUC 0.8017. Final PR-AUC is **+0.1879 above target**.

The tuning gain on training CV was +0.00126, smaller than Day 2 CV standard deviation 0.05432. The gain is inside split variation and is not a robust tuning breakthrough.

## Final model choice and error analysis
The tuned four-feature Logistic Regression (`Glucose`, `BMI`, `Age`, `Pregnancies`) had the highest training-only CV PR-AUC and is easier to explain than ensembles. Random Forest, Extra Trees, XGBoost, HistGradientBoosting and full-feature Logistic Regression had lower CV PR-AUC.

Across all eight numeric predictors, the highest-error substantial slice was `SkinThickness >= 36`: 14/30 errors (46.7%). The `SkinThickness <= 20` slice had 3/22 errors (13.6%), a 3.42x difference. The 36+ group was represented in training/validation (115 records) and had a positive rate of 49.6%. This is an observed pattern, not a causal explanation.

## Run the project
Tested with Python 3.13 and versions pinned in `requirements.txt`.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Run notebooks in order: `day1_scoping_eda_baseline.ipynb` through `day5_handover_evaluation.ipynb`.

Run the model on a new CSV containing `Glucose`, `BMI`, `Age`, `Pregnancies`:
```bash
python predict.py --input sample_unseen_intake.csv --output predictions.csv
```
Optional: `--model path/to/final_model.joblib` and `--threshold 0.5`.

## Key files
- `pima_indians_diabetes.csv` — 768-row Pima dataset with named columns.
- Five Day 1–Day 5 notebooks.
- `modeling.py` — shared data loading and feature-engineering utilities.
- `final_model.joblib` — fitted preprocessing + Logistic Regression pipeline.
- `predict.py` — CLI prediction script; `test_inference_smoke.py` — smoke test.
- `feature_log.csv`, `model_comparison_cv.csv`, `random_search_results.csv`, `error_analysis_test_rows.csv`, `error_slice_summary.csv` — experiment evidence.
- `REPORT.md` / `REPORT.pdf` — report; `PRESENTATION.md` / `.pptx` — presentation.

## Limitations
The Pima cohort is small, historical and narrowly sampled. One holdout does not establish external performance; scores are not clinically calibrated. External validation, calibration, subgroup review, clinical governance and monitoring are required before any real-world use.
