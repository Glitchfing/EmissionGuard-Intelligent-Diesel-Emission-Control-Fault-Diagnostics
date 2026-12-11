# EmissionGuard
## Intelligent Diesel Emission Control & Fault Diagnostics

EmissionGuard is an offline research application for context-aware monitoring of diesel exhaust aftertreatment systems. It focuses on diesel particulate filter (DPF) restriction, selective catalytic reduction (SCR) conversion, sensor integrity and thermal behavior.

> **Research prototype:** the included generator creates synthetic, physics-inspired data. It is not calibrated to a particular engine, validated on production equipment, certified for emissions compliance, or intended to control an engine, dosing system or regeneration process.

## Capabilities
- Reproducible 1 Hz multivariate synthetic sensor runs with six scenarios and a separate hidden-truth file.
- CSV ingestion and schema/data-quality validation.
- Apparent NOx conversion, flow-conditioned DPF pressure residuals, SCR/thermal residuals and causal rolling features.
- Run-level train/validation/test splits; fault classification, 60-second efficiency forecasting and exploratory anomaly detection.
- MATLAB functions for independent numerical calculations.
- Rolling-window algorithm benchmarks and automated tests.
- Optional offline PySide6 desktop dashboard; CLI is the primary interface.

## Quick start
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,desktop]"
python -m emissionguard.cli simulate --config configs/smoke.json  # quick local smoke run\n# Full proposed dataset: python -m emissionguard.cli simulate --config configs/simulation.json
python -m emissionguard.cli validate --input data/raw/sensors.csv
python -m emissionguard.cli train
python -m emissionguard.cli anomaly
python -m emissionguard.cli evaluate  # prints metrics from the latest training run
python -m emissionguard.cli benchmark
pytest
python desktop/app.py
```

Run commands from the repository root. The generated data and reports are written beneath `data/` and `reports/`. Model artifacts are written beneath `artifacts/`.

## Data and scientific cautions
The simulator creates correlated load, flow, temperature, pressure and NOx signals using illustrative relationships. It does not solve detailed catalyst chemistry or reproduce a specific engine. Synthetic scenario labels are known only because the simulator generated them; good test scores on these labels do not establish real-world diagnostic performance.

The measured apparent conversion is `100 * (NOx_in - NOx_out) / NOx_in` when both concentrations are valid, aligned and on the same basis. It is not a regulatory mass-emissions calculation. DPF pressure is interpreted relative to a healthy reference conditioned on exhaust flow and temperature, not a universal threshold. Sensor bias and component degradation may be observationally ambiguous.

The classifier excludes hidden truth columns, scenario names, run identifiers and future values. Splits are by independent run to reduce temporal leakage. Forecasting targets the measured apparent conversion 60 seconds later within the same run. No remaining-useful-life estimate is made.

## Project structure
```
configs/                  simulator configuration
src/emissionguard/        simulator, ingestion, analytics, ML, CLI
desktop/                  optional PySide6 interface
matlab/                   independent MATLAB functions
tests/                    automated validation
data/raw, data/truth/     generated sensor and hidden truth data
reports/                  actual run manifests and metrics
artifacts/                trained models
```

## MATLAB
Open `matlab/` in MATLAB and run the functions on exported CSV fixtures. Python/MATLAB parity is reported only when MATLAB has actually been run; the Python test suite does not claim MATLAB execution.

## Limitations
All coefficients and fault mechanisms are illustrative assumptions. Real deployments require licensed experimental data, sensor timing/alignment metadata, calibration, domain-expert review, uncertainty analysis and independent validation. Diagnostic outputs are research indicators, not maintenance instructions or safety decisions.
