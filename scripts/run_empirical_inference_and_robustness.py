"""
Stage D: Empirical Statistical Inference, Regime Audit, Diebold-Mariano Tests,
Stationary Block Bootstrap CIs, Parameter Stability, and Multi-Start Robustness.

Reads:
  results/final_research/empirical/empirical_calibration_panel_full.parquet
  results/final_research/out_of_sample/empirical_oos_panel_full.parquet
  results/final_research/empirical/regime_classification_panel_full.parquet

Outputs:
  results/final_research/empirical/empirical_regime_summary.csv
  results/final_research/empirical/empirical_annual_summary.csv
  results/final_research/empirical/empirical_full_summary.csv
  results/final_research/empirical/regime_audit_and_overlaps.csv
  results/final_research/empirical/regime_transition_matrix.csv
  results/final_research/statistical_tests/dm_test_results.csv
  results/final_research/statistical_tests/holm_adjusted_tests_empirical.csv
  results/final_research/statistical_tests/empirical_block_bootstrap_cis.csv
  results/final_research/statistical_tests/regime_oos_bootstrap_comparisons.csv
  results/final_research/robustness/parameter_stability_summary.csv
  results/final_research/robustness/multistart_robustness.csv
"""
import os
import sys
import time
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.calibration.fast_engine import FastSurfaceEvaluator, ACTIVE_OBJECTIVES
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.utils.constants import DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS

OUT_BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
OUT_EMP = os.path.join(OUT_BASE, "empirical")
OUT_OOS = os.path.join(OUT_BASE, "out_of_sample")
OUT_STAT = os.path.join(OUT_BASE, "statistical_tests")
OUT_ROB = os.path.join(OUT_BASE, "robustness")
CACHE_DIR = os.path.join(OUT_BASE, "checkpoints", "processed_surfaces")
for d in [OUT_EMP, OUT_STAT, OUT_ROB]:
    os.makedirs(d, exist_ok=True)

OBJS = list(ACTIVE_OBJECTIVES)
PAIRS = [
    ("L1_dollar", "L2_relative"),
    ("L1_dollar", "L3_vega"),
    ("L1_dollar", "L5_spread"),
    ("L2_relative", "L3_vega"),
    ("L2_relative", "L5_spread"),
    ("L3_vega", "L5_spread"),
]


def newey_west_dm(loss_a: np.ndarray, loss_b: np.ndarray, bandwidth: int = None):
    """
    Diebold-Mariano test with Newey-West HAC variance and Harvey-Leybourne-Newbold (1997)
    finite-sample adjustment (t_{T-1} reference distribution).
    Tests H0: E[loss_a - loss_b] = 0.
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 15:
        return {"dm_stat": np.nan, "p_value": np.nan, "mean_d": np.nan, "se_d": np.nan, "n_obs": T, "bandwidth": 0}

    if bandwidth is None:
        # Andrews / Newey-West rule of thumb: floor(4 * (T/100)^(2/9))
        bandwidth = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))

    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma_0 = float(np.mean(dc ** 2))
    lrv = gamma_0
    for lag in range(1, bandwidth + 1):
        gamma_k = float(np.mean(dc[lag:] * dc[:-lag]))
        w = 1.0 - lag / (bandwidth + 1.0)
        lrv += 2.0 * w * gamma_k

    # Guard non-positive HAC variance with gamma_0 floor
    if lrv <= 0.0:
        lrv = gamma_0
    var_bar = max(lrv / T, 1e-18)
    se_d = math.sqrt(var_bar)
    dm_stat = d_bar / se_d

    # HLN adjustment factor for h=1 (equals sqrt((T - 1) / T) for h=1)
    hln_factor = math.sqrt((T - 1.0) / T)
    dm_hln = dm_stat * hln_factor
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=T - 1)))

    return {
        "dm_stat": float(dm_hln),
        "dm_stat_unadj": float(dm_stat),
        "p_value": p_val,
        "mean_d": d_bar,
        "se_d": se_d,
        "n_obs": T,
        "bandwidth": bandwidth,
    }


def stationary_block_bootstrap_indices(n: int, mean_block_len: float, n_boot: int, rng: np.random.Generator):
    """
    Politis & Romano (1994) stationary bootstrap index matrix (n_boot, n).
    Preserves chronological dependence via geometric block lengths (p = 1 / mean_block_len).
    """
    p_new_block = 1.0 / mean_block_len
    idx_mat = np.empty((n_boot, n), dtype=np.int32)
    # Initial positions
    cur = rng.integers(0, n, size=n_boot, dtype=np.int32)
    idx_mat[:, 0] = cur
    for t in range(1, n):
        restart = rng.random(size=n_boot) < p_new_block
        new_starts = rng.integers(0, n, size=n_boot, dtype=np.int32)
        cur = np.where(restart, new_starts, (cur + 1) % n)
        idx_mat[:, t] = cur
    return idx_mat


def audit_regimes(reg_panel: pd.DataFrame, calib_dates: set):
    """Audit historical regime definitions, overlaps, missing indicators, and transitions."""
    df = reg_panel.copy()
    df["calibrated"] = df["date"].isin(calib_dates)
    df_2014 = df[df["date"] >= "2014-01-01"].copy().reset_index(drop=True)

    vov_thresh = float(df["vol_of_vol_20d"].quantile(0.85))
    # Evaluate individual regime condition triggers to quantify rule overlaps
    conds = {
        "Emp_04_Acute_Crisis": (df_2014["vix_close"] >= 32.0) | ((df_2014["vix_close"] >= 28.0) & (df_2014["ret_5d"] <= -0.04)),
        "Emp_10_Vol_Expansion_Shock": (df_2014["vix_chg_5d"] >= 6.0) & (df_2014["vix_close"] >= 20.0),
        "Emp_05_PostCrisis_Recovery": (df_2014["vix_drawdown_from_peak"] <= -0.22) & (df_2014["ret_20d"] >= 0.03) & (df_2014["vix_close"] >= 16.0) & (df_2014["vix_close"] <= 28.0),
        "Emp_07_Bear_Downtrend": (df_2014["ret_60d"] <= -0.06) & (df_2014["vix_close"] >= 20.0),
        "Emp_06_High_Vol_of_Vol": (df_2014["vol_of_vol_20d"] >= vov_thresh) & (df_2014["vix_close"] >= 18.0),
        "Emp_03_Elevated_Tension": (df_2014["vix_close"] > 19.0) & (df_2014["vix_close"] <= 28.0),
        "Emp_08_High_Realized_Vol": (df_2014["realized_vol_20d"] >= 0.22) & (df_2014["vix_close"] >= 17.0),
        "Emp_01_LowVol_Bull": (df_2014["vix_close"] < 13.0) & (df_2014["ret_60d"] >= 0.02),
        "Emp_09_Extreme_Compression": (df_2014["realized_vol_20d"] <= 0.08) & (df_2014["vix_close"] <= 14.0),
        "Emp_02_Normal_Steady": (df_2014["vix_close"] >= 13.0) & (df_2014["vix_close"] <= 19.0),
    }
    cond_df = pd.DataFrame(conds)
    df_2014["n_rules_triggered"] = cond_df.sum(axis=1)

    audit_rows = []
    for reg_name in sorted(conds.keys()):
        assigned = df_2014["regime"] == reg_name
        triggered = cond_df[reg_name]
        audit_rows.append({
            "regime": reg_name,
            "n_days_2014_2025": int(assigned.sum()),
            "n_calibrated_days": int((assigned & df_2014["calibrated"]).sum()),
            "n_raw_rule_triggers": int(triggered.sum()),
            "n_overridden_by_higher_priority": int((triggered & (~assigned)).sum()),
            "mean_vix": float(df_2014.loc[assigned, "vix_close"].mean()) if assigned.any() else np.nan,
            "mean_rv20": float(df_2014.loc[assigned, "realized_vol_20d"].mean()) if assigned.any() else np.nan,
            "is_retrospective_threshold": reg_name == "Emp_06_High_Vol_of_Vol",
            "vov_85th_quantile_threshold": vov_thresh if reg_name == "Emp_06_High_Vol_of_Vol" else np.nan,
        })
    df_reg_audit = pd.DataFrame(audit_rows)
    df_reg_audit.to_csv(os.path.join(OUT_EMP, "regime_audit_and_overlaps.csv"), index=False)

    # Transition matrix across consecutive days in 2014-2025
    regs_seq = df_2014["regime"].tolist()
    trans = pd.crosstab(pd.Series(regs_seq[:-1], name="from_regime"), pd.Series(regs_seq[1:], name="to_regime"))
    trans.to_csv(os.path.join(OUT_EMP, "regime_transition_matrix.csv"))
    print(f"Regime audit complete: {len(df_2014)} trading days (2014-2025), multi-rule overlap days={int((df_2014['n_rules_triggered'] > 1).sum())}", flush=True)


class _FastAdapter:
    def __init__(self, ev, obj_name):
        self._ev = ev; self._obj_name = obj_name; self.N = ev.N
    def evaluate(self, theta):
        return self._ev.evaluate_objective(theta, self._obj_name)


def _multistart_worker(task):
    date_str, regime, day_dict = task
    starts = [
        ("S0_Default", DEFAULT_INITIAL_GUESS.copy()),
        ("S1_HighKappa", np.array([5.0, 0.04, 0.50, -0.75, 0.04])),
        ("S2_LowVol", np.array([1.2, 0.015, 0.25, -0.55, 0.015])),
        ("S3_CrisisHighVol", np.array([3.0, 0.09, 0.80, -0.85, 0.12])),
        ("S4_FlatSkew", np.array([2.0, 0.04, 0.35, -0.35, 0.04])),
    ]
    ev = FastSurfaceEvaluator(
        S0=float(day_dict["spot"][0]),
        strikes=day_dict["strike"],
        maturities=day_dict["tau"],
        market_prices_eu=day_dict["mid_european"],
        rates=day_dict["rate"],
        dividends=day_dict["div_yield"],
        is_call=day_dict["is_call"],
        bid_ask_spreads=day_dict["spread"],
        market_ivs_eu=day_dict["iv_european"],
        provider_ivs=day_dict["implied_volatility"],
        n_quad=64,
    )
    rows = []
    for obj in OBJS:
        adapter = _FastAdapter(ev, obj)
        for sname, th0 in starts:
            res = levenberg_marquardt(adapter, th0.copy(), DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS, max_iter=100)
            th = res.optimal_theta
            rows.append({
                "date": date_str, "regime": regime, "objective": obj, "start_id": sname,
                "converged": bool(res.converged), "iterations": int(res.iterations),
                "loss": float(res.loss),
                "kappa": float(th[0]), "theta_param": float(th[1]),
                "sigma_v": float(th[2]), "rho": float(th[3]), "v0": float(th[4]),
            })
    return rows


def run_multistart_robustness(calib_df: pd.DataFrame, workers: int = 8):
    """Select up to 2 representative days per empirical regime (20 days) and run 5 starts x 4 objectives."""
    t0 = time.time()
    sample_dates = []
    for reg, grp in calib_df.groupby("regime"):
        u_dates = sorted(grp["date"].unique())
        picks = [u_dates[len(u_dates) // 3], u_dates[(2 * len(u_dates)) // 3]] if len(u_dates) >= 2 else u_dates
        for d in picks:
            sample_dates.append((d, reg))

    years_needed = sorted({int(d[:4]) for d, _ in sample_dates})
    date_set = {d for d, _ in sample_dates}
    surfaces = {}
    for yr in years_needed:
        df_y = pd.read_parquet(os.path.join(CACHE_DIR, f"processed_{yr}.parquet"))
        df_y = df_y[df_y["quote_date"].isin(date_set)]
        for d_str, grp in df_y.groupby("quote_date"):
            surfaces[d_str] = {
                "spot": grp["spot"].to_numpy(dtype=np.float64),
                "strike": grp["strike"].to_numpy(dtype=np.float64),
                "tau": grp["tau"].to_numpy(dtype=np.float64),
                "mid_european": grp["mid_european"].to_numpy(dtype=np.float64),
                "rate": grp["rate"].to_numpy(dtype=np.float64),
                "div_yield": grp["div_yield"].to_numpy(dtype=np.float64),
                "is_call": (grp["option_type"] == "C").to_numpy(),
                "spread": grp["spread"].to_numpy(dtype=np.float64),
                "iv_european": grp["iv_european"].to_numpy(dtype=np.float64),
                "implied_volatility": grp["implied_volatility"].to_numpy(dtype=np.float64),
            }

    tasks = [(d, reg, surfaces[d]) for d, reg in sample_dates if d in surfaces]
    ms_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(_multistart_worker, tasks):
            ms_rows.extend(res_list)

    df_ms = pd.DataFrame(ms_rows)
    df_ms.to_csv(os.path.join(OUT_ROB, "multistart_raw.csv"), index=False)

    # Summarize basin consistency per (date, objective)
    sum_rows = []
    for (d, reg, obj), grp in df_ms.groupby(["date", "regime", "objective"]):
        conv_g = grp[grp["converged"]]
        p_cols = ["kappa", "theta_param", "sigma_v", "rho", "v0"]
        if len(conv_g) >= 2:
            vals = conv_g[p_cols].to_numpy()
            med = np.median(vals, axis=0)
            max_dev = float(np.max(np.linalg.norm(vals - med, axis=1)))
            loss_rel_spread = float((conv_g["loss"].max() - conv_g["loss"].min()) / max(conv_g["loss"].min(), 1e-12))
        else:
            max_dev, loss_rel_spread = np.nan, np.nan
        sum_rows.append({
            "date": d, "regime": reg, "objective": obj,
            "n_starts": len(grp), "n_converged": len(conv_g),
            "max_theta_l2_dev_from_median": max_dev,
            "loss_rel_spread": loss_rel_spread,
        })
    df_ms_sum = pd.DataFrame(sum_rows)
    df_ms_sum.to_csv(os.path.join(OUT_ROB, "multistart_robustness.csv"), index=False)
    print(f"Multi-start robustness complete ({len(tasks)} days x 5 starts x 4 obj = {len(df_ms)} runs) in {time.time()-t0:.1f}s", flush=True)


def run_empirical_inference():
    t0 = time.time()
    print("=" * 75)
    print("STAGE D: EMPIRICAL STATISTICAL INFERENCE & ROBUSTNESS")
    print("=" * 75, flush=True)

    calib_df = pd.read_parquet(os.path.join(OUT_EMP, "empirical_calibration_panel_full.parquet"))
    oos_df = pd.read_parquet(os.path.join(OUT_OOS, "empirical_oos_panel_full.parquet"))
    reg_panel = pd.read_parquet(os.path.join(OUT_EMP, "regime_classification_panel_full.parquet"))

    audit_regimes(reg_panel, set(calib_df["date"].unique()))

    # Strict 1-day-ahead OOS panel
    strict_oos = oos_df[oos_df["is_strict_1d"]].copy()

    # 1. Full, Regime, and Annual Empirical Summaries
    def summarize_group(c_grp, o_grp):
        return {
            "n_calib_days": int(len(c_grp)),
            "n_converged": int(c_grp["converged"].sum()),
            "convergence_rate_pct": float(c_grp["converged"].mean() * 100.0),
            "mean_iterations": float(c_grp["iterations"].mean()),
            "mean_time_sec": float(c_grp["elapsed_sec"].mean()),
            "mean_kappa": float(c_grp["kappa"].mean()),
            "std_kappa": float(c_grp["kappa"].std()),
            "mean_theta": float(c_grp["theta_param"].mean()),
            "std_theta": float(c_grp["theta_param"].std()),
            "mean_sigma_v": float(c_grp["sigma_v"].mean()),
            "std_sigma_v": float(c_grp["sigma_v"].std()),
            "mean_rho": float(c_grp["rho"].mean()),
            "std_rho": float(c_grp["rho"].std()),
            "mean_v0": float(c_grp["v0"].mean()),
            "std_v0": float(c_grp["v0"].std()),
            "feller_violation_pct": float((~c_grp["feller_satisfied"]).mean() * 100.0),
            "mean_feller_ratio": float(c_grp["feller_ratio"].mean()),
            "median_feller_ratio": float(c_grp["feller_ratio"].median()),
            "median_cond_J": float(c_grp["cond_J"].replace([np.inf, -np.inf], np.nan).median()),
            "median_cond_JtJ": float(c_grp["cond_JtJ"].replace([np.inf, -np.inf], np.nan).median()),
            "median_cond_J_scaled": float(c_grp["cond_J_scaled"].replace([np.inf, -np.inf], np.nan).median()),
            "is_dollar_rmse": float(c_grp["is_dollar_rmse"].mean()),
            "is_dollar_mae": float(c_grp["is_dollar_mae"].mean()),
            "is_rel_rmse": float(c_grp["is_rel_rmse"].mean()),
            "is_iv_rmse": float(c_grp["is_iv_rmse"].mean()),
            "is_iv_mae": float(c_grp["is_iv_mae"].mean()),
            "is_spread_norm_rmse": float(c_grp["is_spread_norm_rmse"].mean()),
            "is_bid_ask_cov_pct": float(c_grp["is_bid_ask_coverage_pct"].mean()),
            "n_oos_1d_days": int(len(o_grp)),
            "oos_dollar_rmse": float(o_grp["oos_dollar_rmse"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_dollar_mae": float(o_grp["oos_dollar_mae"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_rel_rmse": float(o_grp["oos_rel_rmse"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_iv_rmse": float(o_grp["oos_iv_rmse"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_iv_mae": float(o_grp["oos_iv_mae"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_spread_norm_rmse": float(o_grp["oos_spread_norm_rmse"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_bid_ask_cov_pct": float(o_grp["oos_bid_ask_coverage_pct"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_cir_dollar_rmse": float(o_grp["oos_cir_dollar_rmse"].mean()) if len(o_grp) > 0 else np.nan,
            "oos_cir_iv_rmse": float(o_grp["oos_cir_iv_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        }

    # Full sample summary
    full_rows = []
    for obj in OBJS:
        rec = {"objective": obj}
        rec.update(summarize_group(calib_df[calib_df["objective"] == obj], strict_oos[strict_oos["objective"] == obj]))
        full_rows.append(rec)
    pd.DataFrame(full_rows).to_csv(os.path.join(OUT_EMP, "empirical_full_summary.csv"), index=False)

    # Regime summary (distinguishing calibration-date regime vs evaluation-date regime for OOS)
    reg_rows = []
    for reg in sorted(calib_df["regime"].unique()):
        for obj in OBJS:
            c_g = calib_df[(calib_df["regime"] == reg) & (calib_df["objective"] == obj)]
            o_cal_g = strict_oos[(strict_oos["calib_regime"] == reg) & (strict_oos["objective"] == obj)]
            o_ev_g = strict_oos[(strict_oos["eval_regime"] == reg) & (strict_oos["objective"] == obj)]
            rec = {"regime": reg, "objective": obj}
            rec.update(summarize_group(c_g, o_cal_g))
            rec["n_oos_eval_regime_days"] = int(len(o_ev_g))
            rec["oos_eval_regime_dollar_rmse"] = float(o_ev_g["oos_dollar_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            rec["oos_eval_regime_iv_rmse"] = float(o_ev_g["oos_iv_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            rec["oos_eval_regime_spread_norm_rmse"] = float(o_ev_g["oos_spread_norm_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            reg_rows.append(rec)
    pd.DataFrame(reg_rows).to_csv(os.path.join(OUT_EMP, "empirical_regime_summary.csv"), index=False)

    # Annual summary
    ann_rows = []
    for yr in sorted(calib_df["year"].unique()):
        for obj in OBJS:
            c_g = calib_df[(calib_df["year"] == yr) & (calib_df["objective"] == obj)]
            o_g = strict_oos[(strict_oos["year"] == yr) & (strict_oos["objective"] == obj)]
            rec = {"year": int(yr), "objective": obj}
            rec.update(summarize_group(c_g, o_g))
            ann_rows.append(rec)
    pd.DataFrame(ann_rows).to_csv(os.path.join(OUT_EMP, "empirical_annual_summary.csv"), index=False)
    print("Saved empirical full, regime, and annual summaries.", flush=True)

    # 2. Full-Sample Diebold-Mariano Tests on Common Next-Day OOS Evaluation Metrics
    # Build aligned date-level matrix across all 4 objectives
    common_dates = sorted(set.intersection(*[set(strict_oos[strict_oos["objective"] == o]["eval_date"]) for o in OBJS]))
    aligned = {}
    for o in OBJS:
        sub = strict_oos[(strict_oos["objective"] == o) & (strict_oos["eval_date"].isin(common_dates))].sort_values("eval_date").reset_index(drop=True)
        # Convert RMSE -> MSE for squared-error loss differential d_t = MSE_A,t - MSE_B,t
        sub["oos_dollar_mse"] = sub["oos_dollar_rmse"] ** 2
        sub["oos_iv_mse"] = sub["oos_iv_rmse"] ** 2
        sub["oos_rel_mse"] = sub["oos_rel_rmse"] ** 2
        sub["oos_spread_norm_mse"] = sub["oos_spread_norm_rmse"] ** 2
        aligned[o] = sub

    dm_metrics = [
        ("oos_dollar_mse", "Dollar MSE"),
        ("oos_iv_mse", "IV MSE"),
        ("oos_rel_mse", "Relative MSE"),
        ("oos_spread_norm_mse", "Spread-Norm MSE"),
        ("oos_dollar_mae", "Dollar MAE"),
        ("oos_iv_mae", "IV MAE"),
    ]
    dm_rows = []
    for mcol, mlabel in dm_metrics:
        for obj_a, obj_b in PAIRS:
            la = aligned[obj_a][mcol].to_numpy(dtype=np.float64)
            lb = aligned[obj_b][mcol].to_numpy(dtype=np.float64)
            res = newey_west_dm(la, lb)
            dm_rows.append({
                "metric": mcol,
                "metric_label": mlabel,
                "obj_a": obj_a,
                "obj_b": obj_b,
                "n_obs": res["n_obs"],
                "bandwidth": res["bandwidth"],
                "mean_d": res["mean_d"],
                "se_d": res["se_d"],
                "dm_stat": res["dm_stat"],
                "p_value_raw": res["p_value"],
                "direction": f"{obj_a} better" if res["mean_d"] < 0 else f"{obj_b} better",
            })
    df_dm = pd.DataFrame(dm_rows)
    df_dm["p_value_holm"] = np.nan
    df_dm["significant_holm_5pct"] = False
    for mcol, grp in df_dm.groupby("metric"):
        rej, padj, _, _ = multipletests(grp["p_value_raw"].fillna(1.0).to_numpy(), alpha=0.05, method="holm")
        df_dm.loc[grp.index, "p_value_holm"] = padj
        df_dm.loc[grp.index, "significant_holm_5pct"] = rej
    df_dm.to_csv(os.path.join(OUT_STAT, "dm_test_results.csv"), index=False)
    df_dm.to_csv(os.path.join(OUT_STAT, "holm_adjusted_tests_empirical.csv"), index=False)
    print("Saved DM test results and Holm-adjusted p-values.", flush=True)

    # 3. Stationary Block Bootstrap CIs (2,000 reps, mean block length = 10 days) for Full Sample OOS
    rng = np.random.default_rng(20261129)
    n_obs = len(common_dates)
    boot_mat = stationary_block_bootstrap_indices(n_obs, mean_block_len=10.0, n_boot=2000, rng=rng)
    boot_emp_rows = []
    boot_metrics = ["oos_dollar_rmse", "oos_iv_rmse", "oos_rel_rmse", "oos_spread_norm_rmse", "oos_bid_ask_coverage_pct"]
    for mcol in boot_metrics:
        for obj in OBJS:
            vals = aligned[obj][mcol].to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(vals)
            # Paired block bootstrap using nanmean
            b_means = np.nanmean(vals[boot_mat], axis=1)
            boot_emp_rows.append({
                "scope": "full_sample", "comparison": obj, "metric": mcol,
                "n_obs": int(np.sum(valid_mask)),
                "point_est": float(np.nanmean(vals)),
                "ci_low_95": float(np.quantile(b_means, 0.025)),
                "ci_high_95": float(np.quantile(b_means, 0.975)),
            })
        for obj_a, obj_b in PAIRS:
            va = aligned[obj_a][mcol].to_numpy(dtype=np.float64)
            vb = aligned[obj_b][mcol].to_numpy(dtype=np.float64)
            diff_b = np.nanmean(va[boot_mat] - vb[boot_mat], axis=1)
            boot_emp_rows.append({
                "scope": "full_sample", "comparison": f"{obj_a}_minus_{obj_b}", "metric": f"diff_{mcol}",
                "n_obs": int(np.sum(np.isfinite(va - vb))),
                "point_est": float(np.nanmean(va - vb)),
                "ci_low_95": float(np.quantile(diff_b, 0.025)),
                "ci_high_95": float(np.quantile(diff_b, 0.975)),
            })
    pd.DataFrame(boot_emp_rows).to_csv(os.path.join(OUT_STAT, "empirical_block_bootstrap_cis.csv"), index=False)

    # Regime-specific paired block bootstrap comparisons (accounting for sparse irregular spacing)
    reg_boot_rows = []
    for reg in sorted(strict_oos["calib_regime"].unique()):
        reg_dates = sorted(set.intersection(*[
            set(strict_oos[(strict_oos["objective"] == o) & (strict_oos["calib_regime"] == reg)]["eval_date"])
            for o in OBJS
        ]))
        if len(reg_dates) < 5:
            continue
        reg_aligned = {
            o: strict_oos[(strict_oos["objective"] == o) & (strict_oos["eval_date"].isin(reg_dates))].sort_values("eval_date").reset_index(drop=True)
            for o in OBJS
        }
        rb_idx = stationary_block_bootstrap_indices(len(reg_dates), mean_block_len=min(5.0, max(2.0, len(reg_dates) / 5.0)), n_boot=2000, rng=rng)
        for mcol in ["oos_dollar_rmse", "oos_iv_rmse", "oos_spread_norm_rmse"]:
            for obj_a, obj_b in PAIRS:
                va = reg_aligned[obj_a][mcol].to_numpy(dtype=np.float64)
                vb = reg_aligned[obj_b][mcol].to_numpy(dtype=np.float64)
                diff_b = np.nanmean(va[rb_idx] - vb[rb_idx], axis=1)
                ci_lo, ci_hi = float(np.quantile(diff_b, 0.025)), float(np.quantile(diff_b, 0.975))
                reg_boot_rows.append({
                    "calib_regime": reg, "metric": mcol, "obj_a": obj_a, "obj_b": obj_b,
                    "n_days": len(reg_dates),
                    "mean_diff": float(np.nanmean(va - vb)),
                    "ci_low_95": ci_lo, "ci_high_95": ci_hi,
                    "significant_95_boot": (ci_lo > 0) or (ci_hi < 0),
                    "direction": f"{obj_a} better" if np.nanmean(va - vb) < 0 else f"{obj_b} better",
                })
    pd.DataFrame(reg_boot_rows).to_csv(os.path.join(OUT_STAT, "regime_oos_bootstrap_comparisons.csv"), index=False)

    # 4. Day-to-day Parameter Stability on strictly consecutive trading days
    spy_df = pd.read_parquet(os.path.join(PROJECT_ROOT, "data", "external_clean", "spy_daily.parquet"))
    spy_df["date_str"] = pd.to_datetime(spy_df["date"]).dt.strftime("%Y-%m-%d")
    spy_cal = sorted(spy_df[spy_df["date_str"] >= "2014-01-01"]["date_str"].unique())
    cal_idx = {d: i for i, d in enumerate(spy_cal)}

    stab_rows = []
    for obj in OBJS:
        sub = calib_df[calib_df["objective"] == obj].sort_values("date").reset_index(drop=True)
        dates_s = sub["date"].tolist()
        consec_mask = np.array([
            (dates_s[i] in cal_idx and dates_s[i + 1] in cal_idx and (cal_idx[dates_s[i + 1]] - cal_idx[dates_s[i]] == 1))
            for i in range(len(dates_s) - 1)
        ])
        rec = {"objective": obj, "n_consec_pairs": int(consec_mask.sum())}
        for p in ["kappa", "theta_param", "sigma_v", "rho", "v0"]:
            vals = sub[p].to_numpy(dtype=np.float64)
            diffs = np.abs(vals[1:] - vals[:-1])[consec_mask]
            rec[f"mean_abs_d1_{p}"] = float(np.nanmean(diffs))
            rec[f"median_abs_d1_{p}"] = float(np.nanmedian(diffs))
            rec[f"p95_abs_d1_{p}"] = float(np.nanquantile(diffs, 0.95))
        stab_rows.append(rec)
    pd.DataFrame(stab_rows).to_csv(os.path.join(OUT_ROB, "parameter_stability_summary.csv"), index=False)

    # 5. Multi-Start Robustness Experiment (20 representative surfaces x 5 starts x 4 objectives)
    run_multistart_robustness(calib_df, workers=8)
    print(f"\nSTAGE D COMPLETE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_empirical_inference()
