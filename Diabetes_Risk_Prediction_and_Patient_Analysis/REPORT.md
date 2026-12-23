# Diabetes Risk Prediction and Patient Analysis — Final Report

## The problem
Estimate which participant records have a higher likelihood of a positive diabetes outcome so a research/screening team can prioritise further assessment. This is not a diagnosis. False negatives may miss records warranting follow-up; false positives use screening resources. Day 1 target: 0.4500 PR-AUC.

## What was built
The Pima Indians Diabetes dataset has 768 rows, eight predictors and binary Outcome (500 class 0, 268 class 1). Original owner NIDDK; donor Vincent Sigillito at Johns Hopkins Applied Physics Laboratory. UCI records receipt 9 May 1990 (not a verified collection date); cohort is women aged 21+ of Pima Indian heritage living near Phoenix. Five zero-coded fields are treated as missing and median-imputed inside CV pipelines. Compared Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting and XGBoost. Final model: tuned four-feature Logistic Regression using Glucose, BMI, Age and Pregnancies.

## Results
| Reference | Holdout PR-AUC |
|---|---:|
| Trivial prior baseline | 0.3506 |
| Strong baseline: default Logistic Regression | 0.6356 |
| **Final tuned Logistic Regression** | **0.6379** |
| Day 1 target | **0.4500** |

| Metric | Final holdout |
|---|---:|
| Accuracy | 0.7078 |
| Precision | 0.5714 |
| Recall | 0.6667 |
| F1 | 0.6154 |
| PR-AUC | **0.6379** |
| ROC-AUC | 0.8017 |

Final PR-AUC is **+0.1879 above** target. Final model improved holdout PR-AUC by +0.0023 over untuned strong baseline. Training-CV tuning gain was +0.00126 vs Day 2 CV std 0.05432; this gain is inside split variation and is not a robust tuning breakthrough.

## What it gets wrong
Across all eight numeric predictors, the highest-error substantial slice was SkinThickness >= 36: 14/30 errors (46.7%). The <=20 slice had 3/22 errors (13.6%), a 3.42x difference. The 36+ group had 115 training/validation records and positive rate 49.6%, so it was not absent. This is an observed association, not a causal explanation. Worst 20 cases and feature-level slices are saved in `error_analysis_test_rows.csv` and `error_slice_summary.csv`.

## Decisions
1. PR-AUC retained because the positive class is smaller; stratified train/validation/test split keeps final test out of model selection.
2. Pima has eight predictors, not the previous 19 clinic-intake fields; project was explicitly re-scoped rather than inventing features.
3. Six feature candidates tested individually; small positive gains inconclusive relative to noise, others discarded.
4. Tuned four-feature Logistic Regression selected because it had highest training-only CV PR-AUC and is simpler than lower-scoring ensembles.

## Limitations and next steps
Pima is small, historical and narrowly sampled. One holdout does not establish external performance, and scores are not clinically calibrated. CLI tested on synthetic input and a fresh-folder copy; independent cohort peer review remains to be completed. Next steps: external validation on a representative dataset, calibration assessment, subgroup review and clinical governance before real-world use.
