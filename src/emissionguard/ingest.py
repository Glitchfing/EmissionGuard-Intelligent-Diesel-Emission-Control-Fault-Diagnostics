"""Input schema and quality checks."""
import pandas as pd
REQUIRED = {"run_id","timestamp_s","exhaust_flow_kg_s","dpf_dp_kpa","scr_in_temp_c","nox_in_ppm","nox_out_ppm"}
NUMERIC = ["timestamp_s","rpm","load_pct","ambient_temp_c","exhaust_flow_kg_s","doc_in_temp_c","dpf_in_temp_c","dpf_out_temp_c","dpf_dp_kpa","scr_in_temp_c","scr_out_temp_c","nox_in_ppm","nox_out_ppm"]

def validate_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = sorted(REQUIRED - set(frame.columns))
    if missing: raise ValueError(f"Missing required columns: {missing}")
    out=frame.copy()
    for col in NUMERIC:
        if col in out: out[col]=pd.to_numeric(out[col],errors="coerce")
    duplicates=int(out.duplicated(["run_id","timestamp_s"]).sum())
    nonfinite={c:int((~out[c].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf"))).sum()) for c in NUMERIC if c in out}
    out=out.sort_values(["run_id","timestamp_s"]).reset_index(drop=True)
    monotonic=bool(out.groupby("run_id").timestamp_s.apply(lambda x:x.is_monotonic_increasing).all())
    report={"rows":len(out),"runs":int(out.run_id.nunique()),"duplicate_keys":duplicates,"nonfinite_or_missing":nonfinite,"monotonic_per_run":monotonic,"missing_columns":[]}
    if duplicates: raise ValueError(f"Duplicate (run_id, timestamp_s) keys: {duplicates}")
    if not monotonic: raise ValueError("Timestamps must increase within each run")
    return out, report

def read_csv(path: str):
    return validate_frame(pd.read_csv(path))
