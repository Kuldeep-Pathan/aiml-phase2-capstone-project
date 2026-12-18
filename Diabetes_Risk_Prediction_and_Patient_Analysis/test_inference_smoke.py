"""Synthetic schema/CLI smoke test. This is not external clinical validation."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from predict import REQUIRED_FEATURES, run_predictions

def test_synthetic_intake_smoke():
    rng = np.random.default_rng(42)
    n = 12
    data = {}
    binary = [c for c in REQUIRED_FEATURES if c not in ("BMI", "GenHlth", "MentHlth", "PhysHlth", "Age")]
    for c in REQUIRED_FEATURES:
        if c in binary: data[c] = rng.integers(0, 2, n)
        elif c == "BMI": data[c] = rng.integers(18, 42, n)
        elif c == "GenHlth": data[c] = rng.integers(1, 6, n)
        elif c in ("MentHlth", "PhysHlth"): data[c] = rng.integers(0, 31, n)
        elif c == "Age": data[c] = rng.integers(1, 14, n)
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td)/"synthetic_intake.csv", Path(td)/"predictions.csv"
        pd.DataFrame(data).to_csv(src, index=False)
        result = run_predictions(src, dst, model_path=Path(__file__).with_name("final_model.joblib"))
        assert len(result) == n and dst.exists()
        assert {"positive_class_score", "triage_tier", "screen_refer_flag"}.issubset(result.columns)
        assert result["positive_class_score"].between(0,1).all()
