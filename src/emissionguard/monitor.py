"""Diagnostic evidence aggregation; outputs are advisory research indicators only."""
import numpy as np
import pandas as pd
from .reference import HealthyReference

def analyze_conditions(frame: pd.DataFrame, reference: HealthyReference) -> pd.DataFrame:
    d=reference.transform(frame)
    # Robust scores are descriptive; thresholds must be selected on validation data.
    for col in ["dpf_pressure_residual_kpa","scr_efficiency_residual_pp","thermal_residual_c"]:
        med=d[col].median(); mad=(d[col]-med).abs().median()
        d[col+"_robust_score"]=(d[col]-med)/(1.4826*mad) if mad>0 else np.nan
    d["assessment"]="Review context"
    d.loc[d[["dpf_pressure_residual_kpa_robust_score","scr_efficiency_residual_pp_robust_score","thermal_residual_c_robust_score"]].abs().max(axis=1)<2.5,"assessment"]="No strong residual signal"
    d["diagnostic_caveat"]="Research indicator; sensor and component faults may be indistinguishable."
    return d
