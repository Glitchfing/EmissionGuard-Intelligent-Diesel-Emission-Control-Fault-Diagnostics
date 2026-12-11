"""Command-line entry points."""
import argparse, json
from pathlib import Path
import pandas as pd
from .simulate import generate_from_config
from .ingest import read_csv
from .train import train_models
from .benchmark import run_benchmarks\nfrom .anomaly import detect_anomalies

def main():
    p=argparse.ArgumentParser(prog="emissionguard"); sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("simulate"); s.add_argument("--config",default="configs/simulation.json")
    v=sub.add_parser("validate"); v.add_argument("--input",default="data/raw/sensors.csv")
    sub.add_parser("train"); sub.add_parser("evaluate"); sub.add_parser("benchmark"); sub.add_parser("anomaly")
    args=p.parse_args()
    if args.command=="simulate": print(json.dumps(generate_from_config(args.config),indent=2))
    elif args.command=="validate":
        _,report=read_csv(args.input); Path("reports").mkdir(exist_ok=True); Path("reports/quality_report.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    elif args.command in {"train","evaluate"}:
        path=Path("artifacts/fault_classifier.joblib")
        if args.command=="evaluate" and path.exists(): print("Evaluation metrics:",Path("reports/metrics.json").read_text())
        else: print(json.dumps(train_models(),indent=2))
    elif args.command=="anomaly": print(json.dumps(detect_anomalies(),indent=2))\n    elif args.command=="benchmark":
        df=run_benchmarks(); Path("reports").mkdir(exist_ok=True); df.to_json("reports/benchmark.json",orient="records",indent=2); print(df.to_string(index=False))
if __name__=="__main__": main()
