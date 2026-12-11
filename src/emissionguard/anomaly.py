"""Exploratory anomaly detection calibrated on validation data, never as a fault probability."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score
from .features import trailing_features
from .train import run_split

def detect_anomalies(sensor_path="data/raw/sensors.csv",truth_path="data/truth/ground_truth.csv"):
    sensors=pd.read_csv(sensor_path); truth=pd.read_csv(truth_path)
    split=run_split(truth); sensors["split"]=sensors.run_id.map(split)
    frame=trailing_features(sensors)
    frame=frame.merge(truth[["run_id","timestamp_s","scenario","fault_active"]],on=["run_id","timestamp_s"],how="left")
    cols=[c for c in frame.select_dtypes(include=[np.number]).columns if c not in {"timestamp_s","fault_active"} and not c.startswith("true_")]
    normal_train=(frame.split=="train")&(frame.scenario=="normal")
    normal_val=(frame.split=="validation")&(frame.scenario=="normal")
    test=frame.split=="test"
    model=make_pipeline(SimpleImputer(strategy="median"),IsolationForest(n_estimators=160,contamination="auto",random_state=41,n_jobs=-1))
    model.fit(frame.loc[normal_train,cols])
    # Higher score means more anomalous; choose threshold using healthy validation observations only.
    val_scores=-model.decision_function(frame.loc[normal_val,cols])
    threshold=float(np.quantile(val_scores,.95))
    test_scores=-model.decision_function(frame.loc[test,cols])
    predicted=test_scores>threshold
    actual=frame.loc[test,"fault_active"].astype(bool).to_numpy()
    normal_mask=~actual
    report={"threshold_source":"95th percentile of healthy validation-run anomaly scores","threshold":threshold,
      "precision":float(precision_score(actual,predicted,zero_division=0)),
      "recall":float(recall_score(actual,predicted,zero_division=0)),
      "f1":float(f1_score(actual,predicted,zero_division=0)),
      "false_alerts_per_normal_hour":float(predicted[normal_mask].sum()/(normal_mask.sum()/3600)) if normal_mask.any() else None,
      "warning":"Anomaly score is exploratory and is not a probability or confirmed equipment diagnosis."}
    Path("artifacts").mkdir(exist_ok=True); joblib.dump({"model":model,"features":cols,"threshold":threshold},"artifacts/anomaly_detector.joblib")
    Path("reports").mkdir(exist_ok=True); Path("reports/anomaly_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
