"""CLI inference script for Diabetes Risk Prediction and Patient Analysis.

Loads the saved 19-feature scikit-learn Pipeline (`final_model.joblib`),
validates input clinic intake features, and writes calibrated diabetes
positive-class scores, triage tiers, and screening-priority flags.

Usage:
    python predict.py --input path/to/intake.csv --output path/to/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

REQUIRED_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
]


def assign_triage_tier(prob: float) -> str:
    """Map model score to a triage-priority tier; this is not a calibrated clinical probability."""
    if prob >= 0.30:
        return "High"
    if prob >= 0.15:
        return "Moderate"
    return "Low"


def run_predictions(
    input_path: Path,
    output_path: Path,
    model_path: Path = Path("final_model.joblib"),
    threshold: float = 0.25,
) -> pd.DataFrame:
    """Load saved pipeline, score patient intake rows, and save output CSV."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found at: {input_path}")

    df_raw = pd.read_csv(input_path)
    missing = [col for col in REQUIRED_FEATURES if col not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Input CSV is missing required intake columns: {missing}"
        )

    # Select exact 19 intake-safe features in training order (ignoring Diabetes_binary, Income, Education if present)
    X = df_raw[REQUIRED_FEATURES].copy()
    if X.empty:
        raise ValueError("Input CSV contains no rows to score.")
    if X.isnull().any().any():
        null_cols = X.columns[X.isnull().any()].tolist()
        raise ValueError(
            f"Input contains missing values in columns {null_cols}; impute or complete intake fields before scoring."
        )

    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(X)[:, 1]

    out = df_raw.copy()
    out["positive_class_score"] = np.round(probs, 4)
    out["triage_tier"] = [assign_triage_tier(float(p)) for p in probs]
    out["screen_refer_flag"] = (probs >= threshold).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score compatible survey/intake records for research screening-priority analysis."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to input CSV file."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to write predictions CSV."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "final_model.joblib",
        help="Path to saved joblib model pipeline (default: ./final_model.joblib).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Probability threshold for screening-priority flag (default: 0.25).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scored = run_predictions(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        threshold=args.threshold,
    )
    n_flagged = int(scored["screen_refer_flag"].sum())
    print(
        f"Scored {len(scored):,} rows -> saved to {args.output} "
        f"(flagged {n_flagged:,} [{n_flagged / len(scored) * 100:.1f}%] for HbA1c screening at threshold >= {args.threshold:.2f})."
    )


if __name__ == "__main__":
    main()
