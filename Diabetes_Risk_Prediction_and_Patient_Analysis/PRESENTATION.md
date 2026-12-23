# Five-minute presentation — four slides

## Slide 1 — The problem (minute 1)
A research or screening team needs to prioritise participant records for further assessment. The model estimates likelihood of a positive outcome; it does not diagnose or recommend treatment.

## Slide 2 — What was built (minute 2)
- Pima Indians Diabetes: 768 records, eight predictors, 268 positive outcomes.
- Original owner NIDDK; UCI catalogue records receipt on 9 May 1990.
- Zero-coded missing values handled inside pipelines.
- Compared Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting and XGBoost.
- Final: tuned Logistic Regression using Glucose, BMI, Age and Pregnancies.

## Slide 3 — Results (minute 3)
| Metric | Holdout |
|---|---:|
| Accuracy | 70.78% |
| Precision | 57.14% |
| Recall | 66.67% |
| F1 | 61.54% |
| PR-AUC | **0.6379** |
| ROC-AUC | 0.8017 |

Strong baseline PR-AUC 0.6356; target 0.4500; final gap above target +0.1879. Tuning gain +0.00126 CV PR-AUC was smaller than CV noise 0.05432.

## Slide 4 — Error pattern and next steps (minutes 4–5)
SkinThickness >= 36 slice: 14/30 errors (46.7%); <=20 slice: 3/22 (13.6%). The 36+ group was represented in training/validation (115 records), with positive rate 49.6%. This is an observed association, not causal.

Next: external validation on a larger representative cohort, calibration and subgroup review. This is an educational research prototype only.

## Reviewer questions
1. What is the strong baseline, and how does final PR-AUC compare?
2. Which slice has the highest error rate, how large is it, and what supports the explanation?
3. Why choose Logistic Regression instead of XGBoost or tree ensembles?
