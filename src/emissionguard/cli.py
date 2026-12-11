"""Command-line entry points."""
import argparse
import json
from pathlib import Path
from .simulate import generate_from_config
from .ingest import read_csv
from .train import train_models
from .benchmark import run_benchmarks
from .anomaly import detect_anomalies

def main():
    parser = argparse.ArgumentParser(prog="emissionguard")
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("simulate")
    sim.add_argument("--config", default="configs/simulation.json")
    val = sub.add_parser("validate")
    val.add_argument("--input", default="data/raw/sensors.csv")
    sub.add_parser("train")
    sub.add_parser("evaluate")
    sub.add_parser("benchmark")
    sub.add_parser("anomaly")
    args = parser.parse_args()

    if args.command == "simulate":
        print(json.dumps(generate_from_config(args.config), indent=2))
    elif args.command == "validate":
        _, report = read_csv(args.input)
        Path("reports").mkdir(exist_ok=True)
        Path("reports/quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        print(json.dumps(train_models(), indent=2))
    elif args.command == "evaluate":
        report = Path("reports/metrics.json")
        if not report.exists():
            raise FileNotFoundError("Run 'python -m emissionguard.cli train' first.")
        print(report.read_text(encoding="utf-8"))
    elif args.command == "anomaly":
        print(json.dumps(detect_anomalies(), indent=2))
    elif args.command == "benchmark":
        result = run_benchmarks()
        Path("reports").mkdir(exist_ok=True)
        result.to_json("reports/benchmark.json", orient="records", indent=2)
        print(result.to_string(index=False))

if __name__ == "__main__":
    main()
