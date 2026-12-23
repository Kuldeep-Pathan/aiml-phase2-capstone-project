"""Shared leakage-safe utilities for the Pima Indians Diabetes capstone."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).resolve().with_name("pima_indians_diabetes.csv")
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
STRONG_FEATURES = ["Glucose", "BMI", "Age", "Pregnancies"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def load_pima(path: str | Path = DATA_FILE):
    data = pd.read_csv(path)
    expected = FEATURES + [TARGET]
    missing = [c for c in expected if c not in data.columns]
    if missing: raise ValueError(f"Dataset is missing columns: {missing}")
    if data.empty: raise ValueError("Dataset contains no rows")
    X = data[FEATURES].astype(float).copy()
    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
    y = data[TARGET].astype(int).copy()
    if not set(y.unique()).issubset({0,1}): raise ValueError("Outcome must contain only 0 and 1")
    return X, y

class PimaFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic candidate feature builder; used only inside CV pipelines."""
    def __init__(self, features=None, columns=None): self.features=features; self.columns=columns
    def fit(self, X, y=None): return self
    def transform(self, X):
        d = pd.DataFrame(X, columns=self.columns).copy()
        if "glucose_bmi_ratio" in self.features: d["glucose_bmi_ratio"] = d.Glucose/(d.BMI+1e-6)
        if "age_glucose_interaction" in self.features: d["age_glucose_interaction"] = d.Age*d.Glucose
        if "age_bmi_interaction" in self.features: d["age_bmi_interaction"] = d.Age*d.BMI
        if "glucose_age_ratio" in self.features: d["glucose_age_ratio"] = d.Glucose/(d.Age+1e-6)
        if "pregnancy_glucose_interaction" in self.features: d["pregnancy_glucose_interaction"] = d.Pregnancies*d.Glucose
        if "metabolic_risk_count" in self.features: d["metabolic_risk_count"] = ((d.Glucose>=126).astype(int)+(d.BMI>=30).astype(int)+(d.Age>=45).astype(int))
        return d

def make_logistic_pipeline(C=0.14465894873674118, class_weight="balanced"):
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(C=C,class_weight=class_weight,max_iter=3000,random_state=42))])

def metric_summary(y_true, probabilities, threshold=0.5):
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    pred=(np.asarray(probabilities)>=threshold).astype(int)
    return {"Accuracy":float(accuracy_score(y_true,pred)),"Precision":float(precision_score(y_true,pred,zero_division=0)),"Recall":float(recall_score(y_true,pred,zero_division=0)),"F1":float(f1_score(y_true,pred,zero_division=0)),"PR-AUC":float(average_precision_score(y_true,probabilities)),"ROC-AUC":float(roc_auc_score(y_true,probabilities))}
