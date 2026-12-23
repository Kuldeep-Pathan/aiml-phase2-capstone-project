from pathlib import Path
import subprocess, sys
import pandas as pd
ROOT=Path(__file__).resolve().parent

def test_cli_scores_unseen_input(tmp_path):
    sample=pd.DataFrame({"Pregnancies":[1,4,7,0],"Glucose":[95,135,160,110],"BMI":[24.0,31.5,36.0,28.0],"Age":[25,42,55,31]})
    input_path=tmp_path/"unseen_input.csv"; output_path=tmp_path/"predictions.csv"
    sample.to_csv(input_path,index=False)
    subprocess.run([sys.executable,str(ROOT/"predict.py"),"--input",str(input_path),"--output",str(output_path)],cwd=ROOT,capture_output=True,text=True,check=True)
    scored=pd.read_csv(output_path)
    assert len(scored)==len(sample)
    assert {"diabetes_risk_score","predicted_class_at_0_50","screening_flag"}.issubset(scored.columns)
    assert scored.diabetes_risk_score.between(0,1).all()
