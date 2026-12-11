"""Healthy reference models and context-aware residual indicators."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .features import apparent_efficiency

class HealthyReference:
    def __init__(self):
        self.dp_model=None; self.eta_model=None; self.thermal_model=None
    def fit(self, train: pd.DataFrame, truth: pd.DataFrame | None=None):
        # Reference fits use only known healthy segments from training runs.
        d=train.copy()
        if truth is not None:
            d=d.merge(truth[["run_id","timestamp_s","scenario"]],on=["run_id","timestamp_s"],how="left")
            d=d[d.scenario=="normal"]
        if len(d)<20: raise ValueError("Not enough healthy training observations for reference fitting")
        X=d[["exhaust_flow_kg_s","dpf_in_temp_c"]].fillna(0)
        self.dp_model=RandomForestRegressor(n_estimators=80,max_depth=8,random_state=17,n_jobs=-1).fit(X,d.dpf_dp_kpa)
        eta,_=apparent_efficiency(d.nox_in_ppm,d.nox_out_ppm,d.get("sensor_valid",None))
        ok=np.isfinite(eta)
        Z=d.loc[ok,["scr_in_temp_c","exhaust_flow_kg_s","load_pct"]].fillna(0)
        self.eta_model=RandomForestRegressor(n_estimators=80,max_depth=8,random_state=18,n_jobs=-1).fit(Z,eta[ok])
        self.thermal_model=RandomForestRegressor(n_estimators=60,max_depth=7,random_state=19,n_jobs=-1).fit(d[["load_pct","ambient_temp_c"]].fillna(0),d.dpf_in_temp_c)
        return self
    def transform(self, frame):
        d=frame.copy()
        d["expected_dpf_dp_kpa"]=self.dp_model.predict(d[["exhaust_flow_kg_s","dpf_in_temp_c"]].fillna(0))
        d["dpf_pressure_residual_kpa"]=d.dpf_dp_kpa-d.expected_dpf_dp_kpa
        eta,_=apparent_efficiency(d.nox_in_ppm,d.nox_out_ppm,d.get("sensor_valid",None))
        d["apparent_efficiency_pct"]=eta
        d["expected_efficiency_pct"]=self.eta_model.predict(d[["scr_in_temp_c","exhaust_flow_kg_s","load_pct"]].fillna(0))
        d["scr_efficiency_residual_pp"]=d.apparent_efficiency_pct-d.expected_efficiency_pct
        d["expected_dpf_in_temp_c"]=self.thermal_model.predict(d[["load_pct","ambient_temp_c"]].fillna(0))
        d["thermal_residual_c"]=d.dpf_in_temp_c-d.expected_dpf_in_temp_c
        return d
