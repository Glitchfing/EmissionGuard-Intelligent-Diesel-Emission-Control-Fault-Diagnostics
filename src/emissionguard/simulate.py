"""Reproducible, physics-inspired synthetic aftertreatment sensor generator."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

SCENARIOS = ["normal", "dpf_restriction", "scr_degradation", "nox_sensor_bias", "pressure_sensor_bias", "thermal_anomaly"]
SENSOR_COLUMNS = ["run_id","timestamp_s","rpm","load_pct","ambient_temp_c","exhaust_flow_kg_s","doc_in_temp_c","dpf_in_temp_c","dpf_out_temp_c","dpf_dp_kpa","scr_in_temp_c","scr_out_temp_c","nox_in_ppm","nox_out_ppm","regen_context","sensor_valid","source"]

def _smooth_profile(rng: np.random.Generator, n: int) -> np.ndarray:
    anchors = rng.uniform(8, 92, size=max(4, n // 90))
    return np.clip(np.interp(np.arange(n), np.linspace(0, n-1, len(anchors)), anchors), 3, 98)

def generate(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(config.get("seed", 42)))
    runs, duration = int(config.get("runs", 120)), int(config.get("duration_s", 1800))
    scenarios = list(config.get("scenarios", SCENARIOS))
    if not scenarios or any(s not in SCENARIOS for s in scenarios):
        raise ValueError(f"scenarios must be selected from {SCENARIOS}")
    sensor_rows, truth_rows = [], []
    for run in range(runs):
        scenario = scenarios[run % len(scenarios)]
        n = duration
        load = _smooth_profile(rng, n)
        ambient = rng.uniform(10, 38)
        flow = np.maximum(0.025, 0.0018 * load + rng.normal(0, 0.008, n))
        rpm = np.clip(650 + 25 * load + rng.normal(0, 45, n), 600, 2600)
        thermal_eq = ambient + 105 + 4.1 * load
        temp = np.empty(n); temp[0] = ambient + 45
        for t in range(1, n):
            temp[t] = temp[t-1] + 0.035 * (thermal_eq[t] - temp[t-1]) + rng.normal(0, 1.1)
        doc = temp + rng.normal(0, 2, n)
        dpf_in = temp - 8 + rng.normal(0, 2, n)
        dpf_out = dpf_in - 7 + rng.normal(0, 1.5, n)
        scr_in = temp - 18 + rng.normal(0, 2, n)
        scr_out = scr_in - 3 + rng.normal(0, 1.5, n)
        onset = int(rng.integers(n//4, max(n//4+1, 3*n//4)))
        severity = np.zeros(n)
        severity[onset:] = np.linspace(0, rng.uniform(0.45, 0.9), n-onset)
        soot = np.clip(0.08 + (severity if scenario == "dpf_restriction" else 0) + rng.normal(0, .008, n), 0, 1)
        health = np.clip(0.98 - (severity if scenario == "scr_degradation" else 0) + rng.normal(0, .006, n), .1, 1)
        dp_true = 1.2*flow + 5.0*flow**2 + 3.2*soot*flow + rng.normal(0, .025, n)
        dp_measured = dp_true.copy()
        if scenario == "pressure_sensor_bias": dp_measured += severity * 0.8
        if scenario == "thermal_anomaly":
            dpf_out += severity * 35
            scr_in += severity * 25
        nox_in_true = np.maximum(20, 90 + 5.2*load + rng.normal(0, 12, n))
        thermal_factor = 1 / (1 + np.exp(-(scr_in - 205) / 28))
        flow_factor = np.clip(1.0 - 0.10 * flow, .65, 1.0)
        eta_true = np.clip(health * thermal_factor * flow_factor, 0, .96)
        nox_out_true = nox_in_true * (1-eta_true)
        nox_in = nox_in_true + rng.normal(0, 3, n)
        nox_out = nox_out_true + rng.normal(0, 3, n)
        if scenario == "nox_sensor_bias": nox_out += severity * 35
        regen = (rng.random(n) < .008)
        valid = rng.random(n) > .003
        # Sensor noise/bias is applied after latent physical values are computed.
        for t in range(n):
            sensor_rows.append([f"run_{run:03d}",t,rpm[t],load[t],ambient,flow[t],doc[t],dpf_in[t],dpf_out[t],dp_measured[t],scr_in[t],scr_out[t],nox_in[t],nox_out[t],bool(regen[t]),bool(valid[t]),"synthetic"])
            truth_rows.append([f"run_{run:03d}",t,scenario,bool(t>=onset and scenario!="normal"),severity[t],soot[t],health[t],nox_in_true[t],nox_out_true[t],dp_true[t]])
    sensors = pd.DataFrame(sensor_rows, columns=SENSOR_COLUMNS)
    truth = pd.DataFrame(truth_rows, columns=["run_id","timestamp_s","scenario","fault_active","severity","latent_soot_index","latent_catalyst_health","true_nox_in_ppm","true_nox_out_ppm","true_dp_kpa"])
    return sensors, truth

def generate_from_config(path: str):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    sensors, truth = generate(config)
    sensor_path, truth_path = Path(config["output_sensor"]), Path(config["output_truth"])
    sensor_path.parent.mkdir(parents=True, exist_ok=True); truth_path.parent.mkdir(parents=True, exist_ok=True)
    sensors.to_csv(sensor_path, index=False); truth.to_csv(truth_path, index=False)
    manifest = {"source":"synthetic","seed":config.get("seed"),"runs":int(config["runs"]),"duration_s":int(config["duration_s"]),"rows":len(sensors),"scenario_counts":truth.groupby("scenario").run_id.nunique().to_dict(),"warning":"Illustrative simulation; not calibrated or experimental."}
    p=Path(config.get("manifest","reports/manifest.json")); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest
