> **Scope note:** The target is self-reported BRFSS diabetes/prediabetes status, not undiagnosed disease or future onset. Model scores are not calibrated clinical probabilities and are not diagnostic.

# Presentation, Reviewer Q&A & Retrospective — Diabetes Risk Prediction and Patient Analysis

## Part C — 5-Minute Presentation Deck (4 Slides)

### Slide 1 (Minute 1): The Problem & Decision
- **Who uses this:** Community clinic outreach coordinators and triage nurses.
- **What changes:** Deciding which walk-in adults get an immediate confirmatory HbA1c / fasting glucose blood test versus routine annual follow-up.
- **Why it matters:** Missing an diabetes-positive adult risks severe complications (~4x worse than running a low-cost confirmatory blood test).

### Slide 2 (Minute 2): What We Built & Honest Benchmark
- **Data:** 253,680 adult records from the 2015 CDC BRFSS survey (13.93% positive diabetes/prediabetes rate).
- **Mid-week intake adaptation:** Re-scoped from 21 to **19 intake-safe clinical/lifestyle features** (removing `Income` & `Education`) and risk-score ranking (`HistGradientBoostingClassifier` Pipeline).
- **Strong baseline:** 4-feature `LogisticRegression` (`GenHlth`, `HighBP`, `BMI`, `Age`) — already covers 74.4% of the path from trivial (`0.1393`) to target (`0.4500`).

### Slide 3 (Minute 3): Honest Results (Baseline -> Final -> Gap)
- **Trivial Baseline (Majority):** `0.1393` PR-AUC
- **Strong Baseline (LR 4-col):** `0.3705` Test PR-AUC (`0.3823` 5-fold CV)
- **Final Tuned HGB (19-col):** **`0.4215` Test PR-AUC** (`0.4345` 5-fold CV, `0.8255` ROC-AUC, `0.0977` Brier)
- **Gap to Day 1 Target (`0.4500`):** **`-0.0285` Test PR-AUC** (`-0.0155` CV). Gain over strong baseline (`+0.0510`) is ~3x CV noise (`0.0172`–`0.0192`), while tuning gain (`+0.0010` CV) and feature engineering (`+0.0002` CV) sit inside noise.

### Slide 4 (Minutes 4–5): The Finding ("Minute 4") & Next Steps
- **Key Discovery:** Error rate @0.25 is **16.0x higher on `HeartDiseaseorAttack = 1` (42.93%, `n=4,766`)** and **15.6x higher on `GenHlth = 5` (41.85% @0.25 / 32.14% @0.50, `n=2,461`)** than `GenHlth = 1` (`2.68%` @0.25 / `2.53%` @0.50, `n=9,037`), because poor-health adults are genuinely mixed (`38.06%` train positive rate alongside other chronic conditions; entropy `0.9585 bits`).
- **Clinical takeaway:** Coarse telephone survey features hit an information ceiling around `0.42–0.43` PR-AUC; next step is prospective validation against laboratory-confirmed HbA1c outcomes plus waist circumference and family-history intake fields.

---

## Part D — Reviewer Questions Prepared

1. **What is your baseline, and how much did your model actually beat it by?**  
   Trivial baseline is `0.1393` PR-AUC; 1-rule clinical heuristic (`GenHlth >= 3 & HighBP == 1`) is `0.2466`; our **non-trivial strong baseline** (4-feature Logistic Regression) is **`0.3705`** test (`0.3823` CV). Our final 19-feature model scores **`0.4215`** test (`0.4345` CV), beating the strong baseline by **`+0.0510`** test (`+0.0522` CV).
2. **Is that improvement bigger than the variation you get from reshuffling your data?**  
   Yes — our 5-fold CV split-to-split spread is `0.0172` (21-col) / `0.0192` (19-col), so the `+0.0522` gain over the strong baseline is nearly **3x the noise spread**. By contrast, our Day 3 engineered features (`+0.00021`) and Day 4 hyperparameter tuning (`+0.00104`) were smaller than noise and documented honestly as such.
3. **Where is your model wrong, and is it wrong in a pattern?**  
   Yes — error scales monotonically with `GenHlth` and `BMI`, peaking @0.25 in `HeartDiseaseorAttack = 1` (`42.93%`, 16.0x `GenHlth=1`) and `GenHlth = 5` (`41.85%` @0.25 / `32.14%` @0.50) due to high positive-class entropy (`38.06%` train positive rate alongside non-diabetic chronic illnesses), while the worst high-confidence misses are asymptomatic/normal-BMI diabetics invisible without lab tests.
4. **What decision did you make that you are least confident about?**  
   Keeping the 24,206 exact-feature profile collisions (`9.54%` of rows) in both train and test at population frequency rather than deduplicating rows; I would test sensitivity by evaluating CV PR-AUC on deduplicated unique clinical profiles.
5. **What would you do differently if you started again on Monday?**  
   Set the `GOOD ENOUGH` target after inspecting a quick linear baseline or seek a dataset containing family history and physical anthropometrics (waist-to-hip ratio), rather than expecting engineered combinations of low-cardinality binaries to unlock `+0.015` PR-AUC on gradient boosted trees.
6. **If this went into production tomorrow, what would break first?**  
   **Distribution shift and missingness at walk-in intake:** BRFSS 2015 is a U.S. telephone survey with zero missing values and respondents who may already know their diabetes diagnosis (biasing `GenHlth`), whereas real walk-in patients have missing fields, different age/BMI demographics, and a clinic population with independently measured laboratory outcomes — so `predict.py` explicitly rejects missing values until a validated clinical imputation policy is agreed upon, and score reliability in `GenHlth = 4–5` would drift first.

---

## Part E — Peer Review Checklist (Ready for Cohort Swap)
When reviewing a peer repository:
- Can I understand the problem, user, and decision from `README.md` alone?
- Is a non-trivial strong baseline reported right next to the final score?
- Are all preprocessing steps safely inside a `Pipeline` / fold boundary?
- Which decision in `DECISION_LOG.md` has a questionable trade-off, and what evidence tests it?

---

## Part F — Honest Retrospective
- **Biggest time sink & worth it?** Testing 8 engineered features one-at-a-time across 5-fold CV and inspecting individual worst-20 rows plus training-slice entropy. Worth it: prevented shipping bloated, noisy features and surfaced the `GenHlth=5` 14x slice error finding.
- **Which day's decision most shaped the final result?** Day 1's choice of PR-AUC + Day 2's non-trivial 4-feature Logistic Regression baseline, which immediately revealed that simple clinical rules already capture ~75% of achievable signal and exposed the Day 3/4 ceiling honestly.
- **What I believed on Day 1 that turned out to be wrong:** I believed domain-engineered ratios and metabolic-syndrome interactions would push `HistGradientBoostingClassifier` past `0.4500` PR-AUC; instead, tree ensembles already learned those interactions from raw discrete bins (`+0.00021` gain).
- **What I will do differently in Phase 3:** Establish the strong linear baseline and noise spread early, verify whether the dataset's raw signal ceiling matches the business threshold before promising `0.45+`, and assess probability calibration and subgroup performance alongside headline metrics from Day 2 onward.
