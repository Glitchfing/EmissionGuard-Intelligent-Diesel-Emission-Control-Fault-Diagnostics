"""Causal, run-boundary-safe sensor features."""
import numpy as np
import pandas as pd

def apparent_efficiency(nox_in, nox_out, valid=None, min_inlet=1.0):
    a=np.asarray(nox_in,dtype=float); b=np.asarray(nox_out,dtype=float)
    if a.shape != b.shape: raise ValueError("NOx arrays must have identical shapes")
    mask=np.isfinite(a)&np.isfinite(b)&(a>min_inlet)&(b>=0)
    if valid is not None: mask &= np.asarray(valid,dtype=bool)
    eta=np.full(a.shape,np.nan); eta[mask]=100*(a[mask]-b[mask])/a[mask]
    return eta, mask

def trailing_features(frame: pd.DataFrame, windows=(10,30,60)) -> pd.DataFrame:
    parts=[]
    for _, g in frame.groupby("run_id",sort=False):
        x=g.copy()
        eta,valid=apparent_efficiency(x.nox_in_ppm,x.nox_out_ppm,x.get("sensor_valid",None))
        x["apparent_efficiency_pct"]=eta
        x["efficiency_valid"]=valid
        x["efficiency_delta"]=x.apparent_efficiency_pct.diff()
        for col in ["dpf_dp_kpa","exhaust_flow_kg_s","scr_in_temp_c","apparent_efficiency_pct"]:
            s=x[col]
            x[f"{col}_lag1"]=s.shift(1)
            for w in windows:
                roll=s.rolling(w,min_periods=1)
                x[f"{col}_mean_{w}"]=roll.mean()
                x[f"{col}_std_{w}"]=roll.std(ddof=0)
                x[f"{col}_slope_{w}"]=s.diff().rolling(w,min_periods=2).mean()
        parts.append(x)
    return pd.concat(parts).sort_index()

def future_efficiency_target(frame: pd.DataFrame, horizon=60):
    return frame.groupby("run_id",sort=False)["apparent_efficiency_pct"].shift(-horizon)
