"""CLI inference for the Pima diabetes research model.
Usage: python predict.py --input sample_unseen_intake.csv --output predictions.csv
Scores are for educational screening prioritisation, not clinical diagnosis.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
REQUIRED_FEATURES=["Glucose","BMI","Age","Pregnancies"]

def run_predictions(input_path:Path, output_path:Path, model_path:Path|None=None, threshold:float=0.5):
    if not 0<=threshold<=1: raise ValueError("threshold must be between 0 and 1")
    model_path=model_path or Path(__file__).resolve().with_name("final_model.joblib")
    if not model_path.exists(): raise FileNotFoundError(f"Saved model not found: {model_path}")
    if not input_path.exists(): raise FileNotFoundError(f"Input CSV not found: {input_path}")
    frame=pd.read_csv(input_path)
    missing=[c for c in REQUIRED_FEATURES if c not in frame.columns]
    if missing: raise ValueError(f"Input CSV is missing required columns: {missing}")
    X=frame[REQUIRED_FEATURES].astype(float).copy()
    X[["Glucose","BMI"]]=X[["Glucose","BMI"]].replace(0,np.nan)
    if X.empty: raise ValueError("Input CSV contains no rows")
    pipeline=joblib.load(model_path); probs=pipeline.predict_proba(X)[:,1]
    out=frame.copy(); out["diabetes_risk_score"]=np.round(probs,4)
    out["predicted_class_at_0_50"]=(probs>=0.5).astype(int); out["screening_flag"]=(probs>=threshold).astype(int)
    output_path.parent.mkdir(parents=True,exist_ok=True); out.to_csv(output_path,index=False)
    return out

def main():
    parser=argparse.ArgumentParser(description="Score Pima-compatible diabetes records")
    parser.add_argument("--input",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path(__file__).resolve().with_name("final_model.joblib"))
    parser.add_argument("--threshold",type=float,default=0.5); args=parser.parse_args()
    result=run_predictions(args.input,args.output,args.model,args.threshold)
    print(f"Scored {len(result)} rows; wrote {args.output.name}")
if __name__=="__main__": main()
