# Heston Stochastic Volatility Calibration Engine

**Analytical-Jacobian Calibration, 400,000-Surface Monte Carlo Recovery, and Twelve-Year Empirical Evaluation Across Market Regimes (`SPY`, 2014–2025)**

---

## 1. Objective

Most empirical option-pricing studies treat the calibration loss weights as a minor numerical detail compared to model dynamics. When a parametric model faces market microstructure noise or structural misspecification, however, changing the residual weights changes both estimator variance and the pseudo-true parameter vector.

This repository provides a Numba-accelerated Heston (1993) calibration engine and evaluates **four non-redundant weighted nonlinear least-squares objectives** under identical bounds, quadrature, and initialisation:

| Label | Objective Family | Residual Weight $w_i$ | Statistical Motivation |
| :--- | :--- | :--- | :--- |
| **`L1_dollar`** | Dollar SSE | $1$ | Asymptotically efficient MLE under homoscedastic dollar error |
| **`L2_relative`** | Relative SSE | $1 / \max(\|C_i\|, 0.01)$ | Multiplicative / percentage error model |
| **`L3_vega`** | Vega-Weighted SSE | $1 / \max(\mathcal{V}_i^{\text{BS}}, 10^{-6})$ | First-order Taylor approximation to implied-volatility error |
| **`L5_spread`** | Spread-Weighted SSE | $1 / \max(s_i, 0.01)$ | Liquidity-weighted GLS (Cont & Tankov, 2004, Ch. 13.2) |

*(An initial codebase audit identified a fifth implied-volatility MSE label that evaluated the first-order Taylor approximation identical to `L3_vega`; it was deprecated cleanly, leaving `L1`, `L2`, `L3`, and `L5` as distinct estimators while computing exact Black–Scholes IV strictly for common-mask evaluation.)*

---

## 2. System & Research Architecture (One-Page PDF)

- **One-page visual architecture blueprint:** [`docs/architecture_one_page.pdf`](docs/architecture_one_page.pdf)
- **Concise technical report:** [`docs/heston_calibration_short_report.pdf`](docs/heston_calibration_short_report.pdf)

![System Architecture](docs/figures/architecture_diagram.png)

---

## 3. Repository Structure & Modules

```text
heston_calibration_project/
├── .github/workflows/ci.yml           # Automated Ruff lint, pytest suite, and demo checks
├── pyproject.toml                     # Package configuration, pytest & ruff settings
├── requirements.txt                   # Runtime Python dependencies
├── LICENSE                            # MIT License
├── data/
│   └── external_clean/                # Causal SPY, VIX, Treasury, and 252d trailing dividends
├── docs/
│   ├── architecture_one_page.pdf      # One-page landscape architecture schematic (.tex + .pdf)
│   ├── heston_calibration_short_report.pdf  # Concise 5-page technical report (.tex + .pdf)
│   ├── REPRODUCE.md                   # Exact execution order, seeds, and hyperparameters
│   └── figures/architecture_diagram.png
├── src/
│   ├── pricing/
│   │   ├── heston_cf.py               # Branch-cut-safe Albrecher et al. (2007) CF (phi_2)
│   │   ├── heston_price.py            # Adaptive & vectorized fixed-quadrature European pricer
│   │   └── heston_jacobian.py         # Cui et al. (2017) analytical Jacobian (dC/dTheta)
│   ├── preprocessing/
│   │   ├── fast_loader.py             # Vectorized JSON option chain loader & curve merger
│   │   ├── filters.py                 # 11-step Bakshi-Cao-Chen (1997) filter + OTM selector
│   │   ├── deamericanize.py           # Exact 200-step CRR American early-exercise stripping
│   │   └── forward_curve.py           # Put-call parity implied dividend diagnostic check
│   ├── calibration/
│   │   ├── fast_engine.py             # Numba-JIT CRR, CF+Jacobian, BS IV & 4-obj evaluator
│   │   ├── objectives.py              # Reference 4-objective NumPy wrapper + exact IV eval
│   │   ├── levenberg_marquardt.py     # Box-constrained Marquardt LM trust-region optimiser
│   │   └── runner.py                  # Daily panel calibration CLI runner
│   ├── simulation/
│   │   ├── regime_configs.py          # 10 synthetic parameter regimes (R01..R10)
│   │   ├── synthetic_surface.py       # Synthetic OTM Heston option surface generator
│   │   ├── noise.py                   # Additive dollar noise & synthetic bid-ask spreads
│   │   └── monte_carlo.py             # Controlled cross-objective Monte Carlo harness
│   ├── analysis/
│   │   ├── regime_classifier_10.py    # 10-regime historical SPY+VIX classifier (Emp_01..Emp_10)
│   │   └── statistics.py              # HAC Diebold-Mariano, dispersion, Feller, conditioning
│   └── utils/
│       ├── constants.py               # HestonParams container, bounds, Feller condition check
│       └── quadrature.py              # Gauss-Legendre & Gauss-Laguerre quadrature nodes
├── scripts/
│   ├── run_demo.py                    # Self-contained quickstart demo (zero raw data needed)
│   ├── validate_and_benchmark.py      # Mathematical parity & numerical validation checks
│   ├── build_clean_external_data.py   # Causal external input builder (no look-ahead bfill)
│   ├── audit_historical_data.py       # 12-year raw JSON inventory and missing-day audit
│   ├── preprocess_full_panel.py       # Full-panel BCC97 filtering, CRR EEP & Parquet caching
│   ├── run_10regime_massive_simulation.py  # Streaming 100,000-surface Monte Carlo engine
│   ├── consolidate_synthetic_400k.py  # 400k consolidation + paired t/Wilcoxon/McNemar/bootstrap
│   ├── run_full_empirical_calibration.py   # Parallel 2,978-day x 4-objective empirical calibration
│   ├── run_full_oos_evaluation.py     # Strict 1d OOS pricing (frozen, CIR v0, matched IDs)
│   ├── run_empirical_inference_and_robustness.py  # DM tests, block bootstrap & multi-start
│   ├── apply_final_methodological_corrections.py  # Common valid-IV masking & HAC sensitivity
│   └── generate_final_tables_and_figures.py       # Summary CSVs & figures generator
├── tests/
│   ├── test_pricing_and_jacobian.py
│   ├── test_preprocessing_and_deamericanization.py
│   └── test_calibration_and_inference.py
└── results/final_research/
    ├── calibration_diagnostics.csv    # Summary convergence, iterations, conditioning, Feller
    ├── data_eligibility_audit.csv     # 3,018-day SPY filter attrition & eligibility log
    ├── tables/                        # 30 verified CSV summary tables (table01..table29 + audit)
    ├── statistical_tests/             # Paired tests, HAC DM, Holm p-values & bootstrap CIs
    ├── robustness/                    # Day-to-day stability & 20-day x 5-start uniqueness checks
    └── figures/                       # 22 publication figures (PNG + vector PDF)
```

---

## 4. Quickstart & Automated Checks

### Installation

```bash
pip install -e ".[dev]"
```

### Run Verification Checks (No Raw Market Archive Required)

```bash
# 1. Code style and test suite (branch-cut CF, Cui Jacobian vs FD, CRR parity, filters, 4-obj recovery)
ruff check src tests
pytest -v

# 2. Instant self-contained 4-objective synthetic benchmark
python scripts/run_demo.py

# 3. Mathematical parity & numerical tolerance verification
python scripts/validate_and_benchmark.py
```

Every pull request and push to `main` automatically runs syntax checks, Ruff linting, `pytest -v`, `run_demo.py`, and `validate_and_benchmark.py` across Python 3.11 and 3.12 via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## 5. Data & Key Results

### Pillar I: Synthetic Monte Carlo Recovery (400,000 Fits)

`10` regimes (`R01_LowVol` to `R10_WideSpreadIlliquid`) $\times$ `10,000` surfaces (`28` OTM contracts/surface, Gaussian dollar noise $\sigma \in [\$0.005, \$0.030]$, floor $\$0.001$) $\times$ `4` objectives:

| Objective | Conv. (%) | Mean Iters | RMSE($\kappa$) | RMSE($\theta$) | RMSE($\sigma_v$) | RMSE($\rho$) | Pricing RMSE (\$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L1_dollar`** | **98.67%** | **8.67** | **0.1682** | **0.00048** | **0.0210** | **0.0238** | **0.01245** |
| **`L5_spread`** | 96.65% | 9.27 | 0.3138 | 0.00103 | 0.0394 | 0.0442 | 0.01611 |
| **`L3_vega`** | 88.04% | 12.98 | 1.5408 | 0.09207 | 0.0891 | 0.1357 | 0.02802 |
| **`L2_relative`** | 77.58% | 22.86 | 2.3167 | 0.15351 | 0.1458 | 0.1593 | 0.05452 |

- **`L1_dollar`** wins **149/150** Holm-adjusted paired $t$-comparisons across all surfaces (`148/150` on jointly converged subsets).
- In near-symmetric skew (`R09_NearSymmetricSkew`, $\rho^*=-0.15$) without a minimum-price screen, penny deep-OTM calls trigger $1/C$ and $1/\mathcal{V}$ denominator blow-up, collapsing **`L2`** convergence to **22.02%** (`RMSE(kappa) = 12.1541`) and **`L3`** to **45.07%** (`RMSE(kappa) = 9.4741`).

![Synthetic RMSE Heatmaps](results/final_research/figures/fig05_synthetic_rmse_heatmaps.png)

### Pillar II: Empirical `SPY` Calibration & 1-Day Conditional Pricing (2014–2025)

From `21,034,534` raw American quotes across `2,997` trading days (`3,018` SPY trading days), the 11-step BCC97 filter + OTM selector + surface adequacy screen retains **`2,978` trading days** (`5,678,416` de-Americanised contracts; `11,912` fits), evaluated across **`2,940` strictly consecutive 1-day-ahead pairs** on identical **common valid-IV intersections** (`98.822%` next-day contracts):

| Metric (`2,978` Calib Days / `2,940` 1d Pairs) | `L1_dollar` | `L2_relative` | `L3_vega` | `L5_spread` |
| :--- | :---: | :---: | :---: | :---: |
| **Convergence Rate / Mean Time** | **87.91%** / **0.114s** | 83.38% / 0.218s | 87.34% / 0.132s | 87.74% / 0.127s |
| **Median Scaled Cond. $\kappa(J_{\text{scaled}})$** | 41.46 | 25.76 | **18.17** | 22.85 |
| **Cond. 1d Dollar RMSE (\$) / MAE (\$)** | **0.9287** / **0.6210** | 1.0047 / 0.6585 | 1.0385 / 0.6822 | 1.0393 / 0.6469 |
| **Cond. 1d Common-IV RMSE (%)** | 1.979% | **1.847%** | 1.919% | 1.854% |
| **Cond. 1d Common-IV MAE (%)** | 1.487% | 1.431% | 1.498% | **1.403%** |
| **Cond. 1d Spread-Norm RMSE / Coverage** | 12.985 / 6.512% | 12.817 / 6.313% | 13.431 / 6.345% | **11.716** / **6.643%** |

- **Empirical-Synthetic Reversal (Newey–West HAC DM, `bw=8`, Holm-adjusted):**
  - **`L1_dollar`** significantly wins dollar MSE ($p_{\text{Holm}} \le 3.05\times 10^{-6}$) and long maturities (`181–365d`).
  - **`L2_relative`** and **`L5_spread`** statistically tie on IV MSE (`DM = -1.403, p = 0.3215`) and strongly beat `L1` and `L3` ($p_{\text{Holm}} \le 7.87\times 10^{-6}$).
  - **`L5_spread`** decisively wins IV MAE ($p_{\text{Holm}} \le 1.05\times 10^{-9}$), spread-normalised MSE ($p_{\text{Holm}} \le 1.19\times 10^{-7}$), and bid-ask coverage.

![Synthetic vs Empirical Comparison](results/final_research/figures/fig22_synthetic_vs_empirical_comparison.png)

---

## 6. Technical Report & Reproducibility

- **Short Technical Report (5 pages):** [`docs/heston_calibration_short_report.pdf`](docs/heston_calibration_short_report.pdf)
- **Architecture Schematic (1 page):** [`docs/architecture_one_page.pdf`](docs/architecture_one_page.pdf)
- **Step-by-Step Pipeline Instructions:** [`docs/REPRODUCE.md`](docs/REPRODUCE.md)
- **Summary Datasets:** Browse [`results/final_research/tables/`](results/final_research/tables/) and [`results/final_research/statistical_tests/`](results/final_research/statistical_tests/).

## License

Released under the [MIT License](LICENSE).
