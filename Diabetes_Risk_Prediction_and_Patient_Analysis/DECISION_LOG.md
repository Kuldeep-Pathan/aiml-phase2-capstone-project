# Decision Log — Pima Indians Diabetes Project

## Decision 1 — Metric, target and split
- **Decision:** retain PR-AUC target 0.4500 and use stratified 60% train / 20% validation / 20% final test.
- **Reason:** positive class is 268/768 (34.9%); PR-AUC measures ranking of the smaller positive class.
- **Alternative rejected:** accuracy as the only metric, because it can hide weak positive-class retrieval.
- **Trade-off:** smaller training set increases variance, but a final holdout remains outside model selection.

## Decision 2 — Dataset replacement and re-scope
- **Decision:** replace the CDC BRFSS dataset with the supplied Pima Indians Diabetes dataset.
- **Provenance:** original owner NIDDK; donor Vincent Sigillito (Johns Hopkins Applied Physics Laboratory); UCI records receipt 9 May 1990 (not a verified field-collection date). The cohort is women aged 21+ of Pima Indian heritage living near Phoenix.
- **Alternative rejected:** keeping the prior 19-field clinic-intake schema or fabricating 11 extra fields.
- **Trade-off:** former 19-feature model and CDC-specific interpretations do not survive. Re-scope to eight observed predictors.

## Decision 3 — Missing values and feature engineering
- **Decision:** treat zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI as missing; median-impute inside the pipeline.
- **Alternative rejected:** treating zeros as valid measurements or imputing globally before split.
- **Feature experiments:** six candidates across ratios, interactions and domain knowledge tested individually in five-fold CV. Two tiny positive gains were inconclusive relative to noise; remaining candidates were discarded. No engineered feature retained.

## Decision 4 — Final model and tuning
- **Decision:** tuned four-feature Logistic Regression using Glucose, BMI, Age and Pregnancies.
- **Reason:** highest training-only CV PR-AUC among candidates; simpler to explain and maintain.
- **Alternatives rejected:** full-feature Logistic Regression, Random Forest, Extra Trees, XGBoost and HistGradientBoosting; all had lower CV PR-AUC.
- **Budget:** 20 RandomizedSearchCV configurations, five-fold CV, seed 42. Best CV PR-AUC 0.76367 vs untuned 0.76241; gain +0.00126.
- **Trade-off:** gain is much smaller than Day 2 CV std 0.05432; no robust tuning breakthrough claimed.

## Day 4 error analysis
The highest-error substantial slice was SkinThickness >= 36: 14/30 errors (46.7%). SkinThickness <= 20 had 3/22 errors (13.6%), a 3.42x difference. The 36+ group had 115 training/validation records and positive rate 49.6%; it was not absent. This is an observed association, not a causal claim.

## Day 5 retrospective
The largest time cost was rebuilding and validating the pipeline for the replacement dataset. The most consequential decision was re-scoping from 19 previous intake fields to the eight Pima predictors. Phase 3 should obtain a larger representative dataset and validate calibration/subgroup performance before any real-world use.
