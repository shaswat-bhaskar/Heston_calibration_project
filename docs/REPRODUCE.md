# Reproduction Guide

## 1. Environment Setup

Tested on Python 3.10–3.13 (`numpy>=1.24`, `scipy>=1.10`, `pandas>=2.0`, `numba>=0.57`, `pyarrow>=14.0`, `statsmodels>=0.14`, `matplotlib>=3.7`, `seaborn>=0.13`, `psutil>=5.9`).

```bash
pip install -e ".[dev]"
```

---

## 2. Deterministic Configuration & Hyperparameters

- **Synthetic Monte Carlo (`scripts/run_10regime_massive_simulation.py`):**
  - Master seed: `42` (per-surface seed `42 + regime_index * 1_000_000 + rep`).
  - `10` regimes (`R01..R10`) × `10,000` replications = `100,000` surfaces (`400,000` calibrations across `L1_dollar`, `L2_relative`, `L3_vega`, `L5_spread`).
- **Bootstrap & HAC Inference:**
  - Seed `20261129`, `2,000` replications, stationary block bootstrap expected block length `b = 10.0` trading days.
  - Diebold–Mariano tests use Newey–West HAC variance (`bw = 8` for all attempts `N = 2,940`; `bw = 7` for jointly converged `N = 1,872`) with Harvey–Leybourne–Newbold small-sample adjustment and Holm–Bonferroni correction.
- **Calibration Engine:**
  - Quadrature: `64`-node Gauss–Legendre on $[10^{-4}, 150.0]$.
  - De-Americanisation: `200`-step Numba CRR binomial tree on all surviving contracts.
  - Optimiser: constrained Levenberg–Marquardt (`max_iter=100`, `tol_grad=1e-5`, `tol_step=1e-6`, `lambda_init=1e-2`).
  - Cold start: `[1.5, 0.04, 0.30, -0.70, 0.04]`, bounds `[0.01, 1e-4, 0.01, -0.999, 1e-4]` to `[20.0, 1.5, 3.0, 0.1, 1.5]`.

---

## 3. Execution Pipeline

All commands run from the repository root (`heston_calibration_project/`):

```bash
# 1. Automated checks & self-contained quickstart demo (works without raw market files)
pytest -v
python scripts/run_demo.py
python scripts/validate_and_benchmark.py

# 2. Rebuild causal SPY/VIX/Dividend/Treasury external data (optional; tracked in data/external_clean/)
python scripts/build_clean_external_data.py

# 3. Full 12-year empirical pipeline (requires local JSON archive under data/raw_10yr_json/spy_options/)
python scripts/audit_historical_data.py
python scripts/preprocess_full_panel.py
python scripts/run_full_empirical_calibration.py --workers 10 --max-iter 100 --n-quad 64
python scripts/run_full_oos_evaluation.py

# 4. Synthetic 100,000-surface Monte Carlo sweep & consolidation
python scripts/run_10regime_massive_simulation.py --replications 10000 --workers 6
python scripts/consolidate_synthetic_400k.py

# 5. Statistical inference, methodological masking & final CSV/figure generation
python scripts/run_empirical_inference_and_robustness.py
python scripts/apply_final_methodological_corrections.py
python scripts/generate_final_tables_and_figures.py
```
