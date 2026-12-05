"""
Mathematical Validation & Optional 30-Day Real-Data Benchmark Script.
Verifies:
  1. Quadrature agreement (adaptive vs fixed Gauss-Legendre across short/long maturities).
  2. Numba Heston CF + Cui Jacobian vs pure-NumPy reference implementation.
  3. Numba CRR de-Americanization vs pure-Python CRR across both calls and puts.
  4. Black-Scholes IV inversion round-trip accuracy.
  5. Noiseless parameter recovery across all four active objectives (L1, L2, L3, L5).
  6. Optional 30-day real-data benchmark when local SPY raw JSON files are present.
"""
import os, sys, time
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.fast_loader import FastSPYOptionLoader
from src.preprocessing.filters import apply_filter_pipeline, FilterConfig
from src.preprocessing.deamericanize import compute_eep, deamericanize_daily_vectorized
from src.pricing.heston_price import heston_price_quad, heston_price_fixed_quad
from src.pricing.heston_jacobian import heston_price_and_jacobian
from src.calibration.fast_engine import (
    compute_eep_array_numba, bs_iv_array, FastSurfaceEvaluator, ACTIVE_OBJECTIVES, bs_price_scalar
)
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.utils.quadrature import get_gauss_legendre_nodes_weights
from src.utils.constants import DEFAULT_INITIAL_GUESS

print("=" * 75)
print("1. MATHEMATICAL & NUMERICAL VALIDATION TESTS")
print("=" * 75)

# Test 1A: Heston CF, Quad vs Fixed Quad across short (7d) and long (1y) maturities
nodes, weights = get_gauss_legendre_nodes_weights(64, 1e-4, 150.0)
for T_test in [7.0/365.0, 0.25, 1.0]:
    p_adapt = heston_price_quad(100.0, 100.0, T_test, 0.04, 0.015, 2.0, 0.04, 0.5, -0.75, 0.04, is_call=True)
    p_fixed = heston_price_fixed_quad(100.0, 100.0, T_test, 0.04, 0.015, 2.0, 0.04, 0.5, -0.75, 0.04, nodes, weights, is_call=True)
    assert abs(p_adapt - p_fixed) < 1e-3, f"Quad mismatch at T={T_test}: {p_adapt} vs {p_fixed}"
    print(f"  [PASS] Quadrature check T={T_test:.4f}: adapt={p_adapt:.6f}, fixed={p_fixed:.6f}, diff={abs(p_adapt-p_fixed):.2e}")

# Test 1B: Numba Price & Analytical Jacobian vs Original Python + Finite Diff
K_arr = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
T_arr = np.array([0.25]*5)
r_arr = np.full(5, 0.03)
q_arr = np.full(5, 0.018)
is_call = np.array([False, False, True, True, True])
theta_test = np.array([2.2, 0.045, 0.45, -0.72, 0.038])

p_orig_c, j_orig = heston_price_and_jacobian(100.0, K_arr, 0.25, 0.03, 0.018, *theta_test, nodes, weights, is_call=True)
p_orig = np.where(is_call, p_orig_c, p_orig_c - 100.0*np.exp(-0.018*0.25) + K_arr*np.exp(-0.03*0.25))

eval_fast = FastSurfaceEvaluator(
    100.0, K_arr, T_arr, p_orig, r_arr, q_arr, is_call,
    bid_ask_spreads=np.full(5, 0.10), n_quad=64
)
p_numba, j_numba = eval_fast.compute_model_prices_and_jacobian(theta_test)
p_diff = np.max(np.abs(p_orig - p_numba))
j_diff = np.max(np.abs(j_orig - j_numba))
assert p_diff < 1e-12 and j_diff < 1e-11
print(f"  [PASS] Numba Price & Jacobian vs Original: max |dP|={p_diff:.2e}, max |dJ|={j_diff:.2e}")

# Test 1C: Numba CRR De-Americanization vs vectorized pure-Python compute_eep()
S_t = np.full(5, 100.0)
sig_t = np.full(5, 0.25)
ic_t = np.array([False, False, False, True, True])
K_crr = np.array([85.0, 100.0, 110.0, 100.0, 115.0])
eeps_numba = compute_eep_array_numba(S_t, K_crr, T_arr, r_arr, q_arr, sig_t, ic_t, n_steps=200)
eeps_orig = np.array([compute_eep(S_t[i], K_crr[i], T_arr[i], r_arr[i], q_arr[i], sig_t[i], bool(ic_t[i]), 200) for i in range(5)])
crr_diff = np.max(np.abs(eeps_numba - eeps_orig))
assert crr_diff < 1e-12
df_crr_check = pd.DataFrame({
    "spot": S_t, "strike": K_crr, "tau": T_arr, "rate": r_arr, "div_yield": q_arr,
    "implied_volatility": sig_t, "option_type": np.where(ic_t, "C", "P"),
    "mid": np.full(5, 12.0), "moneyness": K_crr / S_t,
})
df_deam_vec = deamericanize_daily_vectorized(df_crr_check, n_steps=200)
assert np.max(np.abs(df_deam_vec["eep"].to_numpy() - eeps_numba)) < 1e-12
print(f"  [PASS] Numba & Python CRR (200 steps): max |diff|={crr_diff:.2e}, ITM put EEP={eeps_numba[2]:.4f}")

# Test 1D: BS IV inversion round-trip
ivs_rec = bs_iv_array(p_numba, 100.0, K_arr, T_arr, r_arr, q_arr, is_call)
p_rec = np.array([
    heston_price_fixed_quad(100.0, K_arr[i], T_arr[i], r_arr[i], q_arr[i], *theta_test, nodes, weights, bool(is_call[i]))
    for i in range(5)
])
# Check BS price at recovered IV matches p_numba
from src.calibration.fast_engine import bs_price_scalar
p_bs_check = np.array([bs_price_scalar(100.0, K_arr[i], T_arr[i], r_arr[i], q_arr[i], ivs_rec[i], bool(is_call[i])) for i in range(5)])
iv_rt_err = np.max(np.abs(p_bs_check - p_numba))
assert iv_rt_err < 1e-6
print(f"  [PASS] BS IV inversion round-trip price error: {iv_rt_err:.2e}")

# Test 1E: Noiseless parameter recovery under all 4 objectives
class _FastAdapter:
    def __init__(self, ev, obj_name):
        self.ev = ev; self.obj_name = obj_name; self.N = ev.N
    def evaluate(self, theta):
        return self.ev.evaluate_objective(theta, self.obj_name)

K_grid = np.array([85, 90, 95, 100, 105, 110, 115]*3, dtype=np.float64)
T_grid = np.array([0.1]*7 + [0.25]*7 + [0.75]*7, dtype=np.float64)
ic_grid = (K_grid >= 100.0)
r_g = np.full(len(K_grid), 0.03)
q_g = np.full(len(K_grid), 0.018)
dummy_ev = FastSurfaceEvaluator(100.0, K_grid, T_grid, np.ones(len(K_grid)), r_g, q_g, ic_grid, np.full(len(K_grid), 0.05))
true_p, _ = dummy_ev.compute_model_prices_and_jacobian(theta_test)
ev_clean = FastSurfaceEvaluator(100.0, K_grid, T_grid, true_p, r_g, q_g, ic_grid, np.full(len(K_grid), 0.05))
for obj in ACTIVE_OBJECTIVES:
    res = levenberg_marquardt(_FastAdapter(ev_clean, obj), DEFAULT_INITIAL_GUESS.copy(), max_iter=100)
    perr = np.max(np.abs(res.optimal_theta - theta_test))
    assert res.converged and perr < 1e-4, f"Recovery failed for {obj}: {perr}"
    print(f"  [PASS] Noiseless recovery {obj:11s}: max_param_err={perr:.2e}, iters={res.iterations}")

# Test 1F: Optional 30-day real-data benchmark when local SPY JSON data exists
raw_json_dir = os.path.join(PROJECT_ROOT, "data", "raw_10yr_json", "spy_options")
ext_dir = os.path.join(PROJECT_ROOT, "data", "external_clean")
if not os.path.exists(os.path.join(raw_json_dir, "spy_options_data_14.json")):
    print("\n[INFO] Local raw_10yr_json archive not present; skipping optional 30-day empirical benchmark.")
    sys.exit(0)

print("\n" + "=" * 75)
print("2. 30-DAY REAL-DATA BENCHMARK")
print("=" * 75)

fast_loader = FastSPYOptionLoader(raw_json_dir, ext_dir)
cfg = FilterConfig()

# Benchmark 30 days: 10 from 2014, 10 from 2020, 10 from 2024
t_bench_start = time.time()
total_days = 0
t_load_tot = 0.0
t_filt_tot = 0.0
t_deam_tot = 0.0
t_cal_tot = 0.0
t_eval_tot = 0.0

for yr in [2014, 2020, 2024]:
    t0 = time.time()
    daily = fast_loader.load_year_days(yr, max_days=10)
    t_load_tot += time.time() - t0
    for dt, df_raw in sorted(daily.items()):
        t1 = time.time()
        df_f, fres = apply_filter_pipeline(df_raw, cfg)
        t_filt_tot += time.time() - t1
        if not fres.surface_adequate:
            continue
        t2 = time.time()
        eeps = compute_eep_array_numba(
            df_f["spot"].to_numpy(dtype=np.float64),
            df_f["strike"].to_numpy(dtype=np.float64),
            df_f["tau"].to_numpy(dtype=np.float64),
            df_f["rate"].to_numpy(dtype=np.float64),
            df_f["div_yield"].to_numpy(dtype=np.float64),
            df_f["implied_volatility"].to_numpy(dtype=np.float64),
            (df_f["option_type"] == "C").to_numpy(),
            n_steps=200,
        )
        mid_eu = np.maximum(df_f["mid"].to_numpy(dtype=np.float64) - eeps, 1e-6)
        t_deam_tot += time.time() - t2

        t3 = time.time()
        ev = FastSurfaceEvaluator(
            S0=float(df_f["spot"].iloc[0]),
            strikes=df_f["strike"].to_numpy(dtype=np.float64),
            maturities=df_f["tau"].to_numpy(dtype=np.float64),
            market_prices_eu=mid_eu,
            rates=df_f["rate"].to_numpy(dtype=np.float64),
            dividends=df_f["div_yield"].to_numpy(dtype=np.float64),
            is_call=(df_f["option_type"] == "C").to_numpy(),
            bid_ask_spreads=df_f["spread"].to_numpy(dtype=np.float64),
            provider_ivs=df_f["implied_volatility"].to_numpy(dtype=np.float64),
            n_quad=64,
        )
        for obj in ACTIVE_OBJECTIVES:
            res = levenberg_marquardt(_FastAdapter(ev, obj), DEFAULT_INITIAL_GUESS.copy(), max_iter=100)
            t4 = time.time()
            _ = ev.evaluate_common_metrics(res.optimal_theta)
            t_eval_tot += time.time() - t4
        t_cal_tot += time.time() - t3
        total_days += 1

print(f"\nBenchmark Summary ({total_days} representative days across 2014, 2020, 2024):")
print(f"  Load+Parse (30 full JSON loads? No, 3 full JSONs): {t_load_tot:.2f}s")
print(f"  Filter:      {t_filt_tot/total_days*1000:.2f} ms/day")
print(f"  Exact CRR:   {t_deam_tot/total_days*1000:.2f} ms/day")
print(f"  4-Obj Calib+Eval (1 core): {(t_cal_tot)/total_days*1000:.2f} ms/day (incl {t_eval_tot/total_days*1000:.2f} ms/day eval)")
est_1core_min = (t_cal_tot / total_days) * 3000 / 60.0
est_10core_min = est_1core_min / 8.0  # conservative 8x parallel scaling across 10 workers
print(f"  Estimated 3,000-day calibration on 1 core: {est_1core_min:.1f} min")
print(f"  Estimated 3,000-day calibration on 10 workers: {est_10core_min:.1f} min")
