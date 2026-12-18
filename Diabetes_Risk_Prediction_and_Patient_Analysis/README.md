# Diabetes Status Prediction & Screening-Priority Analysis

A five-day capstone using the 2015 CDC BRFSS diabetes health-indicator dataset. The model estimates the dataset's **self-reported diabetes/prediabetes status label** from 19 intake-safe health/lifestyle indicators. It does **not** diagnose diabetes, identify undiagnosed disease, or predict future onset. Scores are not calibrated clinical probabilities. Any clinical deployment requires prospective external validation against laboratory outcomes and clinician oversight.

## Dataset
- File: `diabetes_binary_health_indicators.csv`
- 253,680 adult survey respondents; target `Diabetes_binary` (0/1); positive prevalence about 13.93%.
- Source: 2015 CDC Behavioral Risk Factor Surveillance System (BRFSS) public-use health indicators dataset. The provided CSV is the project reference data.
- Cross-sectional, self-reported survey; potential recall, selection, and diagnosis-awareness bias. No date/time field; stratified random splitting is used.

## Reported results (from the saved run)
| Model | CV PR-AUC | Holdout PR-AUC | Holdout ROC-AUC |
|---|---:|---:|---:|
| Trivial prevalence baseline | 0.1393 | 0.1393 | 0.5000 |
| Strong baseline: 4-feature Logistic Regression | 0.3823 | 0.3705 | 0.8067 |
| Untuned HGB, 19 features | 0.4335 | 0.4197 | 0.8251 |
| Tuned HGB, 19 features | 0.4345 | 0.4215 | 0.8255 |

The final reported holdout PR-AUC is 0.4215 versus the Day 1 target of 0.4500 (shortfall 0.0285). The model beats the strong baseline by 0.0510 holdout PR-AUC. Tuning gain is small relative to fold variation. **Important:** the corrected Day 4 notebook now selects candidates using training-only cross-validation and reserves the holdout for final evaluation; its outputs have been cleared so rerun Day 4 to regenerate the corrected evaluation results and model artifact. Existing metrics above are historical results from the original run, not a claim that the corrected notebook has already been rerun.

## Project structure
```text
Diabetes_Risk_Prediction_and_Patient_Analysis/
├── day1_scoping_eda_baseline.ipynb
├── day2_first_model.ipynb
├── day3_feature_engineering.ipynb
├── day4_tuning_error_analysis.ipynb
├── day5_handover_evaluation.ipynb
├── diabetes_binary_health_indicators.csv
├── final_model.joblib
├── predict.py
├── test_inference_smoke.py
├── requirements.txt
├── DECISION_LOG.md
├── REPORT.md
├── REPORT.pdf
├── PRESENTATION.md
├── PRESENTATION.pptx
└── .gitignore
```

## Setup and run
Use Python 3.13 (the model artifact was rebuilt and smoke-tested with this dependency set), then:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Run notebooks in order (Day 1 to Day 5). Run the CLI from the project root:
```bash
python predict.py --input intake.csv --output predictions.csv
```
The input CSV must contain all 19 feature columns listed in `predict.py`; missing values are rejected. `Diabetes_binary`, `Income`, and `Education` are not required. Output includes `positive_class_score`, `triage_tier`, and `screen_refer_flag`. Thresholds are operational examples, not clinical cutoffs.

## Smoke test
```bash
python -m pytest -q test_inference_smoke.py
```
This synthetic-input test checks the input/output contract only. It is not external validation and does not establish clinical safety.

## Reproducibility and caveats
- All preprocessing/model operations are contained in the saved scikit-learn pipeline.
- Day 4 corrected source uses training-only CV for candidate selection; the holdout is reserved for final reporting. Rerun Day 4 after installing pinned dependencies to refresh `final_model.joblib` and metrics.
- `Brier score` is reported as a scoring metric; no probability-calibration procedure is fitted. Do not interpret scores as calibrated probabilities.
- The serialized model must be loaded with the pinned scikit-learn version used to create it.
- The repository history is retained at the project root.

## Validation note from package preparation
The final model artifact was re-fitted using the recorded HistGradientBoosting settings under scikit-learn 1.8.0 and the exact pinned dependency set above. Its holdout metrics reproduce the recorded values to the displayed precision (PR-AUC 0.4215, ROC-AUC 0.8255, Brier 0.0977). The CLI and synthetic inference smoke test pass without model-version warnings in this runtime. The Day 4 notebook source has been corrected to choose among candidates using training-only cross-validation; rerun notebooks in order to regenerate the full analysis and confirm the final selection from scratch.
