"""Leakage-conscious run-level model training."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\nfrom sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from .features import trailing_features, future_efficiency_target, apparent_efficiency

TRUTH_COLS={"scenario","fault_active","severity","latent_soot_index","latent_catalyst_health","true_nox_in_ppm","true_nox_out_ppm","true_dp_kpa"}
DROP_COLS={"run_id","timestamp_s","source","regen_context","sensor_valid","scenario","fault_active"}
def run_split(truth, seed=42):
    rng=np.random.default_rng(seed); mapping={}
    for _,g in truth.groupby("scenario"):
        ids=np.array(sorted(g.run_id.unique())); rng.shuffle(ids)
        a=max(1,int(.6*len(ids))); b=max(a+1,int(.8*len(ids)))
        for rid in ids[:a]: mapping[rid]="train"
        for rid in ids[a:b]: mapping[rid]="validation"
        for rid in ids[b:]: mapping[rid]="test"
    return mapping

def _feature_columns(df, target):
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in TRUTH_COLS and c not in DROP_COLS and c!=target and not c.startswith("true_")]

def train_models(sensor_path="data/raw/sensors.csv", truth_path="data/truth/ground_truth.csv"):
    sensors=pd.read_csv(sensor_path); truth=pd.read_csv(truth_path)
    mapping=run_split(truth); sensors["split"]=sensors.run_id.map(mapping)
    feat=trailing_features(sensors)
    feat=feat.merge(truth[["run_id","timestamp_s","scenario","fault_active"]],on=["run_id","timestamp_s"],how="left")
    feat["fault_label"]=np.where(feat.fault_active,feat.scenario,"normal")
    feat["future_efficiency_pct"]=future_efficiency_target(feat,60)
    # Only contemporaneous/causal sensor-derived columns enter models.
    cols=[c for c in feat.select_dtypes(include=[np.number]).columns if c not in {"timestamp_s","future_efficiency_pct","fault_active"} and not c.startswith("true_")]
    # Avoid the direct scenario-derived target fields and all identifiers.
    cols=[c for c in cols if c not in {"split"}]
    train=feat.split=="train"; val=feat.split=="validation"; test=feat.split=="test"
    Xtr=feat.loc[train,cols]; Xva=feat.loc[val,cols]; Xte=feat.loc[test,cols]
    majority=make_pipeline(SimpleImputer(strategy="median"),DummyClassifier(strategy="most_frequent"))
    majority.fit(Xtr,feat.loc[train,"fault_label"])
    logistic=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced"))
    logistic.fit(Xtr,feat.loc[train,"fault_label"])
    clf=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),RandomForestClassifier(n_estimators=180,max_depth=12,class_weight="balanced",random_state=42,n_jobs=-1))
    clf.fit(Xtr,feat.loc[train,"fault_label"])
    y_test=feat.loc[test,"fault_label"]
    predictions={"majority":majority.predict(Xte),"logistic_regression":logistic.predict(Xte),"random_forest":clf.predict(Xte)}
    report={"classification":{name:{"macro_f1":float(f1_score(y_test,pred,average="macro")),"balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),"per_class":classification_report(y_test,pred,output_dict=True,zero_division=0)} for name,pred in predictions.items()}}
    # Forecast only features available at t; target is t+60 within each run.
    forecast_cols=[c for c in cols if "apparent_efficiency_pct" not in c and "nox_out_ppm" not in c and "nox_in_ppm" not in c]
    y=feat.future_efficiency_pct
    tr=train & y.notna(); te=test & y.notna()
    Xftr=feat.loc[tr,forecast_cols]; Xfte=feat.loc[te,forecast_cols]
    ridge=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=1.0)).fit(Xftr,y[tr])
    rf=make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(n_estimators=120,max_depth=12,random_state=43,n_jobs=-1)).fit(Xftr,y[tr])
    baseline=feat.loc[te,"apparent_efficiency_pct"].to_numpy(); valid=np.isfinite(baseline)
    def scores(p,mask=None):
        yy=y[te].to_numpy(); m=np.isfinite(yy)&(mask if mask is not None else True)
        return {"mae_pp":float(mean_absolute_error(yy[m],p[m])),"rmse_pp":float(mean_squared_error(yy[m],p[m])**.5),"r2":float(r2_score(yy[m],p[m])) if m.sum()>1 else None}
    pr=ridge.predict(Xfte); pf=rf.predict(Xfte)
    report["forecast"]={"persistence":scores(baseline,valid),"ridge":scores(pr),"random_forest":scores(pf)}
    out=Path("artifacts"); out.mkdir(exist_ok=True)
    joblib.dump({"model":clf,"features":cols},out/"fault_classifier.joblib")
    joblib.dump({"ridge":ridge,"random_forest":rf,"features":forecast_cols},out/"efficiency_forecaster.joblib")
    Path("reports").mkdir(exist_ok=True); Path("reports/metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
