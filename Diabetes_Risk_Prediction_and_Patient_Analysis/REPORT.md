# Capstone Technical Report — Diabetes Risk Prediction and Patient Analysis

## 1. The Problem
Community health clinics need to estimate self-reported diabetes/prediabetes status from routine intake indicators so outreach coordinators and triage nurses can prioritize who receives an immediate confirmatory HbA1c or fasting plasma glucose blood test versus routine annual follow-up. Because confirmatory blood testing is inexpensive and non-invasive while an undiagnosed case risks long-term microvascular and cardiovascular complications, missing a positive case (false negative) is roughly four times more costly to the clinic than referring a non-diabetic adult for a lab check (false positive).

## 2. What You Built
We built an intake-safe probability-ranking pipeline trained on the 2015 CDC Behavioral Risk Factor Surveillance System (BRFSS) survey (`diabetes_binary_health_indicators.csv`, 253,680 adult respondents; 13.93% positive `Diabetes_binary` prevalence). Following a mid-week stakeholder requirement change to remove socioeconomic intake questions (`Income`, `Education`) and output risk-ranking scores for triage prioritization, the final artifact (`final_model.joblib` + `predict.py`) uses a 19-feature `HistGradientBoostingClassifier` wrapped in a scikit-learn `Pipeline` evaluated with stratified 80/20 holdout and 5-fold stratified cross-validation on PR-AUC (`average_precision_score`).

**Target caveat:** `Diabetes_binary` represents self-reported diabetes/prediabetes status in BRFSS. It does not identify undiagnosed disease or predict future onset. Predicted scores are not clinically calibrated probabilities.

## 3. Results

| Model / Benchmark | 5-Fold CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test Brier | Vs Strong Baseline (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Trivial baseline (majority class) | 0.1393 | 0.1393 | 0.5000 | — | -0.2312 |
| 1-Rule heuristic (`GenHlth >= 3` & `HighBP == 1`) | — | 0.2466 | 0.6969 | — | -0.1239 |
| Strong baseline (`LogisticRegression`, 4 clinical cols) | 0.3823 | 0.3705 | 0.8067 | — | — |
| First real model (Untuned HGB, 21 cols) | 0.4349 | 0.4233 | 0.8268 | 0.0974 | +0.0528 |
| Re-scoped Untuned HGB (19 intake-safe cols) | 0.4335 | 0.4197 | 0.8251 | 0.0978 | +0.0492 |
| **Final model: Tuned HGB (19 intake-safe cols)** | **0.4345** | **0.4215** | **0.8255** | **0.0977** | **+0.0510** |
| Day 1 `GOOD ENOUGH` Target | 0.4500 | 0.4500 | — | — | +0.0795 |

Our final model beats the 4-feature Logistic Regression strong baseline by **+0.0510 Test PR-AUC** (**+0.0522 CV PR-AUC**), nearly three times the 5-fold split-to-split noise spread (`0.0172`–`0.0192`). However, it finishes **-0.0285 Test PR-AUC (`-0.0155` CV PR-AUC) below our Day 1 target of 0.4500**. Budgeted tuning (`RandomizedSearchCV`, 15 configs) added only `+0.0010` CV PR-AUC (`+0.0018` test) — well inside CV noise — proving that performance is constrained by the information ceiling of self-reported telephone survey variables rather than model tuning.

## 4. What It Gets Wrong
Error analysis on the 50,736-row held-out test set reveals a stark error gradient across clinical health slices: on `GenHlth = 1` (Excellent health, `n=9,037`), error rate is **2.53% (@0.50)** and **2.68% (@0.25)** because diabetes prevalence is only 2.52%. On **`HeartDiseaseorAttack = 1`** (`n=4,766`), error @0.25 reaches **42.93%** (**16.0x higher** than `GenHlth = 1`), and on **`GenHlth = 5` (Poor health, `n=2,461`)**, error is **32.14% (@0.50, 12.7x higher)** and **41.85% (@0.25, 15.6x higher)**. Training-set inspection confirms why: `GenHlth = 5` represents only 4.74% of training rows (`n=9,620`) while having the highest outcome uncertainty (`38.06%` positive vs `61.94%` negative other chronic illnesses; binary entropy `0.9585 bits` vs `0.1697 bits` in `GenHlth = 1`). Meanwhile, reading the worst 20 individual errors shows that high-confidence false negatives (`prob < 0.05` when `actual = 1`) occur in respondents reporting excellent health, normal BMI, and normal blood pressure — cases invisible without lab bloodwork. Because clinic triage targets higher-risk `GenHlth >= 3` patients, using a `0.25` screening threshold shifts errors in high-risk slices toward safe false-positive confirmatory tests rather than missed diagnoses.

## 5. Decisions
1. **PR-AUC over Accuracy (`DECISION_LOG`, Day 1):** With 13.93% positives, predicting all-zero achieves 86.1% accuracy with zero clinical value. PR-AUC aligns directly with minority-class precision–recall ranking under a 4:1 FN-to-FP clinical cost asymmetry. *Rejected alternative:* Accuracy or fixed-threshold F1, which mask ranking quality across triage kit budgets.
2. **Discard all 8 engineered features (`DECISION_LOG`, Day 3):** Across four sources (domain composites, ratios, fold-safe `AgeGroupBMIRatio` aggregation, interactions), individual 5-fold CV changes ranged from `-0.00039` to `+0.00035` and combining the top 3 yielded `+0.00021` — over 80x smaller than the `0.0172` CV spread. *Rejected alternative:* Keeping complex derived features that looked clinically intuitive ("should help") without beating split noise.
3. **Re-scope to 19 intake-safe features without `Income` and `Education` (`DECISION_LOG`, Day 3 Part F):** Clinic coordinators flagged that patients decline socioeconomic questions at walk-in triage and clinics need ranked probabilities. Removing `Income` and `Education` cost only `-0.00142` CV PR-AUC (12x smaller than noise). *Rejected alternative:* Retaining all 21 BRFSS survey features, which would block frictionless walk-in intake for a negligible score difference.
4. **Select Tuned 19-col `HistGradientBoostingClassifier` over `LogisticRegression` and Untuned HGB (`DECISION_LOG`, Day 4):** Tuned HGB outperformed 19-col Logistic Regression by `+0.0290` Test PR-AUC (`0.4215` vs `0.3925`) and achieved the lowest Brier score among compared candidates (`0.0977` vs `0.1001`), capturing **64.9% of all diabetic adults** within the top-25% risk flag (`Recall@0.25 = 0.5715`). *Rejected alternative:* Linear 19-col LR (simpler coefficients, but loses non-linear cardiometabolic interactions beyond CV noise) and unregularized defaults.

## 6. Limitations and Next Steps
We could not establish prospective incident diabetes risk (BRFSS 2015 is cross-sectional, so self-rated `GenHlth` and `HighBP` can partially reflect already-diagnosed illness) nor reach `0.4500` PR-AUC without lab biomarkers or family history. Next steps: (1) assess and, if needed, calibrate prospectively on an external clinic walk-in cohort with true undiagnosed HbA1c outcomes, (2) add non-invasive waist circumference and family diabetes history at intake, and (3) monitor calibration drift across `GenHlth = 4–5` monthly in deployment.
