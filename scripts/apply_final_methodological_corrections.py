"""
Final Methodological Corrections & Robustness Verification (No Re-Calibration / No Simulation Rerun).

Implements strictly:
  1. Common valid-IV contract mask across all 4 retained objectives (L1, L2, L3, L5) on each date
     for both in-sample calibration surfaces (2,978 days) and next-day conditional pricing (2,977 pairs,
     2,940 strict 1-trading-day pairs), plus matched-contractID, CIR-propagated, moneyness, and maturity bins.
  2. Recomputes IV RMSE, IV MSE, IV MAE, DM tests, stationary block bootstrap CIs, and Holm p-values
     strictly on identical contracts.
  3. Reports Black-Scholes IV inversion failure counts and rates separately for each objective.
  4. Executes a full jointly-converged robustness comparison (1,899 calib days; 1,872 1d OOS pairs),
     retaining all-attempts as the primary specification.
  5. Verifies Newey-West HAC DM test sensitivity across bandwidths bw in [0, 4, 8, 12, 16, 20] and documents
     every missing SPY calendar date & excluded sparse/gap transition explicitly.
  6. Explicitly computes Mean Daily RMSE, Mean Daily MSE, sqrt(Mean Daily MSE), and Pooled RMSE.

Preserves all stored calibrated parameters (kappa, theta_param, sigma_v, rho, v0), convergence flags,
Jacobians, Hessian condition numbers, Feller diagnostics, multistart outputs, and synthetic 400k outputs
completely untouched.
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

from src.calibration.fast_engine import FastSurfaceEvaluator, ACTIVE_OBJECTIVES, bs_iv_array

BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
CACHE_DIR = os.path.join(BASE, "checkpoints", "processed_surfaces")
EXT_DIR = os.path.join(PROJECT_ROOT, "data", "external_clean")
OUT_EMP = os.path.join(BASE, "empirical")
OUT_OOS = os.path.join(BASE, "out_of_sample")
OUT_STAT = os.path.join(BASE, "statistical_tests")

OBJS = list(ACTIVE_OBJECTIVES)
PAIRS = [
    ("L1_dollar", "L2_relative"),
    ("L1_dollar", "L3_vega"),
    ("L1_dollar", "L5_spread"),
    ("L2_relative", "L3_vega"),
    ("L2_relative", "L5_spread"),
    ("L3_vega", "L5_spread"),
]

MNY_BINS = [
    ("Deep_OTM_Put_<0.90", -np.inf, 0.90),
    ("OTM_Put_0.90_0.97", 0.90, 0.97),
    ("ATM_0.97_1.03", 0.97, 1.03),
    ("OTM_Call_1.03_1.10", 1.03, 1.10),
    ("Deep_OTM_Call_>1.10", 1.10, np.inf),
]
MAT_BINS = [
    ("Short_7_30d", 0.0, 30.0),
    ("Medium_31_90d", 30.0, 90.0),
    ("Long_91_180d", 90.0, 180.0),
    ("VeryLong_181_365d", 180.0, 400.0),
]


def _surface_from_group(grp):
    return {
        "spot": grp["spot"].to_numpy(dtype=np.float64),
        "strike": grp["strike"].to_numpy(dtype=np.float64),
        "tau": grp["tau"].to_numpy(dtype=np.float64),
        "dte": grp["dte"].to_numpy(dtype=np.float64),
        "moneyness": grp["moneyness"].to_numpy(dtype=np.float64),
        "mid_european": grp["mid_european"].to_numpy(dtype=np.float64),
        "bid_european": grp["bid_european"].to_numpy(dtype=np.float64),
        "ask_european": grp["ask_european"].to_numpy(dtype=np.float64),
        "rate": grp["rate"].to_numpy(dtype=np.float64),
        "div_yield": grp["div_yield"].to_numpy(dtype=np.float64),
        "is_call": (grp["option_type"] == "C").to_numpy(),
        "spread": grp["spread"].to_numpy(dtype=np.float64),
        "iv_european": grp["iv_european"].to_numpy(dtype=np.float64),
        "implied_volatility": grp["implied_volatility"].to_numpy(dtype=np.float64),
        "contractID": grp["contractID"].to_numpy(),
    }


def _eval_subset(mp: np.ndarray, ev: FastSurfaceEvaluator, bid_eu: np.ndarray, ask_eu: np.ndarray,
                 subset_mask: np.ndarray, mivs: np.ndarray, common_iv_mask: np.ndarray):
    n_p = int(np.sum(subset_mask))
    if n_p == 0:
        return {
            "n_eval_price": 0, "n_eval_iv_common": 0, "n_eval_iv_raw": 0,
            "n_mkt_iv_valid": 0, "n_model_iv_fail": 0, "iv_fail_rate_pct": np.nan,
            "n_iv_fail_on_valid_mkt": 0, "iv_fail_on_valid_mkt_pct": np.nan,
            "dollar_rmse": np.nan, "dollar_mse": np.nan, "dollar_mae": np.nan, "ss_dollar": 0.0,
            "rel_rmse": np.nan, "rel_mse": np.nan, "ss_rel": 0.0,
            "spread_norm_rmse": np.nan, "spread_norm_mse": np.nan, "spread_norm_mae": np.nan, "ss_spread_norm": 0.0,
            "bid_ask_coverage_pct": np.nan,
            "iv_rmse": np.nan, "iv_mse": np.nan, "iv_mae": np.nan, "ss_iv_common": 0.0,
            "iv_rmse_raw": np.nan, "iv_mae_raw": np.nan,
        }

    m_mp = mp[subset_mask]
    m_mk = ev.market_prices[subset_mask]
    m_sp = ev.bid_ask_spreads[subset_mask]
    err = m_mp - m_mk
    rel_e = err / np.maximum(np.abs(m_mk), 0.01)
    sn_e = err / m_sp

    ss_d = float(np.sum(err ** 2))
    ss_r = float(np.sum(rel_e ** 2))
    ss_s = float(np.sum(sn_e ** 2))

    # IV inversion failure diagnostics within this subset
    sub_mkt_ok = np.isfinite(ev.market_ivs_eu[subset_mask])
    sub_mod_ok = np.isfinite(mivs[subset_mask])
    sub_raw_ok = sub_mkt_ok & sub_mod_ok
    sub_com_ok = subset_mask & common_iv_mask

    n_mkt_ok = int(np.sum(sub_mkt_ok))
    n_mod_fail = int(n_p - np.sum(sub_mod_ok))
    n_raw_ok = int(np.sum(sub_raw_ok))
    n_fail_on_valid = int(np.sum(sub_mkt_ok & (~sub_mod_ok)))
    n_com_ok = int(np.sum(sub_com_ok))

    if n_com_ok > 0:
        iv_d_com = mivs[sub_com_ok] - ev.market_ivs_eu[sub_com_ok]
        ss_iv = float(np.sum(iv_d_com ** 2))
        iv_mse = ss_iv / n_com_ok
        iv_rmse = math.sqrt(iv_mse)
        iv_mae = float(np.mean(np.abs(iv_d_com)))
    else:
        ss_iv, iv_mse, iv_rmse, iv_mae = 0.0, np.nan, np.nan, np.nan

    if n_raw_ok > 0:
        iv_d_raw = mivs[subset_mask][sub_raw_ok] - ev.market_ivs_eu[subset_mask][sub_raw_ok]
        iv_rmse_raw = float(np.sqrt(np.mean(iv_d_raw ** 2)))
        iv_mae_raw = float(np.mean(np.abs(iv_d_raw)))
    else:
        iv_rmse_raw, iv_mae_raw = np.nan, np.nan

    return {
        "n_eval_price": n_p,
        "n_eval_iv_common": n_com_ok,
        "n_eval_iv_raw": n_raw_ok,
        "n_mkt_iv_valid": n_mkt_ok,
        "n_model_iv_fail": n_mod_fail,
        "iv_fail_rate_pct": 100.0 * n_mod_fail / n_p,
        "n_iv_fail_on_valid_mkt": n_fail_on_valid,
        "iv_fail_on_valid_mkt_pct": (100.0 * n_fail_on_valid / n_mkt_ok) if n_mkt_ok > 0 else np.nan,
        "dollar_mse": ss_d / n_p,
        "dollar_rmse": math.sqrt(ss_d / n_p),
        "dollar_mae": float(np.mean(np.abs(err))),
        "ss_dollar": ss_d,
        "rel_mse": ss_r / n_p,
        "rel_rmse": math.sqrt(ss_r / n_p),
        "ss_rel": ss_r,
        "spread_norm_mse": ss_s / n_p,
        "spread_norm_rmse": math.sqrt(ss_s / n_p),
        "spread_norm_mae": float(np.mean(np.abs(sn_e))),
        "ss_spread_norm": ss_s,
        "bid_ask_coverage_pct": float(np.mean((m_mp >= bid_eu[subset_mask]) & (m_mp <= ask_eu[subset_mask]))) * 100.0,
        "iv_rmse": iv_rmse,
        "iv_mse": iv_mse,
        "iv_mae": iv_mae,
        "ss_iv_common": ss_iv,
        "iv_rmse_raw": iv_rmse_raw,
        "iv_mae_raw": iv_mae_raw,
    }


def _reval_insample_year_worker(args):
    year, calib_sub_df = args
    df_y = pd.read_parquet(os.path.join(CACHE_DIR, f"processed_{year}.parquet"))
    surf_by_date = {d: _surface_from_group(g) for d, g in df_y.groupby("quote_date", sort=True)}
    calib_by_date = {d: {r["objective"]: r for _, r in g.iterrows()} for d, g in calib_sub_df.groupby("date", sort=True)}

    out_records = []
    for d_str, obj_map in sorted(calib_by_date.items()):
        s = surf_by_date[d_str]
        S0 = float(s["spot"][0])
        ev = FastSurfaceEvaluator(
            S0=S0, strikes=s["strike"], maturities=s["tau"],
            market_prices_eu=s["mid_european"], rates=s["rate"], dividends=s["div_yield"],
            is_call=s["is_call"], bid_ask_spreads=s["spread"],
            market_ivs_eu=s["iv_european"], provider_ivs=s["implied_volatility"], n_quad=64,
        )
        all_mask = np.ones(ev.N, dtype=bool)
        mps, mivs = {}, {}
        for obj in OBJS:
            r = obj_map[obj]
            th = np.array([r["kappa"], r["theta_param"], r["sigma_v"], r["rho"], r["v0"]], dtype=np.float64)
            mp = np.maximum(ev.compute_model_prices(th), 0.0)
            mps[obj] = mp
            mivs[obj] = bs_iv_array(mp, S0, s["strike"], s["tau"], s["rate"], s["div_yield"], s["is_call"])

        # Common valid-IV contract mask across all 4 objectives on date d_str
        common_mask = np.isfinite(ev.market_ivs_eu).copy()
        for obj in OBJS:
            common_mask &= np.isfinite(mivs[obj])

        for obj in OBJS:
            met = _eval_subset(mps[obj], ev, s["bid_european"], s["ask_european"], all_mask, mivs[obj], common_mask)
            out_records.append((d_str, obj, met))
    return year, out_records


def _reval_oos_batch_worker(task):
    pairs_batch, surfaces_by_date, calib_lookup = task
    oos_updates = []
    matched_updates = []
    mny_rows = []
    mat_rows = []

    for d_t, d_next, tr_gap, cal_gap, reg_t, reg_next, cids_t in pairs_batch:
        s = surfaces_by_date[d_next]
        S0_n = float(s["spot"][0])
        ev_n = FastSurfaceEvaluator(
            S0=S0_n, strikes=s["strike"], maturities=s["tau"],
            market_prices_eu=s["mid_european"], rates=s["rate"], dividends=s["div_yield"],
            is_call=s["is_call"], bid_ask_spreads=s["spread"],
            market_ivs_eu=s["iv_european"], provider_ivs=s["implied_volatility"], n_quad=64,
        )
        all_mask = np.ones(ev_n.N, dtype=bool)
        matched_mask = np.isin(s["contractID"], list(cids_t)) if len(cids_t) > 0 else np.zeros(ev_n.N, dtype=bool)
        dt_yr = cal_gap / 365.0

        mp_fr, miv_fr = {}, {}
        mp_cir, miv_cir = {}, {}
        for obj in OBJS:
            c_rec = calib_lookup[(d_t, obj)]
            th = np.array([c_rec["kappa"], c_rec["theta_param"], c_rec["sigma_v"], c_rec["rho"], c_rec["v0"]], dtype=np.float64)
            mp_f = np.maximum(ev_n.compute_model_prices(th), 0.0)
            mp_fr[obj] = mp_f
            miv_fr[obj] = bs_iv_array(mp_f, S0_n, s["strike"], s["tau"], s["rate"], s["div_yield"], s["is_call"])

            v0_c = float(np.clip(th[1] + (th[4] - th[1]) * math.exp(-th[0] * dt_yr), 1e-4, 1.5))
            th_c = th.copy(); th_c[4] = v0_c
            mp_c = np.maximum(ev_n.compute_model_prices(th_c), 0.0)
            mp_cir[obj] = mp_c
            miv_cir[obj] = bs_iv_array(mp_c, S0_n, s["strike"], s["tau"], s["rate"], s["div_yield"], s["is_call"])

        # Common valid-IV masks across all 4 objectives
        mkt_ok = np.isfinite(ev_n.market_ivs_eu)
        com_fr = mkt_ok.copy()
        com_cir = mkt_ok.copy()
        for obj in OBJS:
            com_fr &= np.isfinite(miv_fr[obj])
            com_cir &= np.isfinite(miv_cir[obj])

        for obj in OBJS:
            c_rec = calib_lookup[(d_t, obj)]
            met_f = _eval_subset(mp_fr[obj], ev_n, s["bid_european"], s["ask_european"], all_mask, miv_fr[obj], com_fr)
            met_c = _eval_subset(mp_cir[obj], ev_n, s["bid_european"], s["ask_european"], all_mask, miv_cir[obj], com_cir)
            oos_updates.append((d_t, obj, met_f, met_c))

            if np.any(matched_mask):
                met_m = _eval_subset(mp_fr[obj], ev_n, s["bid_european"], s["ask_european"], matched_mask, miv_fr[obj], com_fr)
                matched_updates.append((d_t, obj, met_m))

            if tr_gap == 1:
                for bname, lo, hi in MNY_BINS:
                    bmask = (s["moneyness"] >= lo) & (s["moneyness"] < hi) if np.isfinite(hi) else (s["moneyness"] >= lo)
                    if np.any(bmask):
                        bm = _eval_subset(mp_fr[obj], ev_n, s["bid_european"], s["ask_european"], bmask, miv_fr[obj], com_fr)
                        bm.update({
                            "calib_date": d_t, "eval_date": d_next, "objective": obj,
                            "moneyness_bin": bname, "calib_converged": bool(c_rec["converged"]),
                        })
                        mny_rows.append(bm)
                for bname, lo, hi in MAT_BINS:
                    bmask = (s["dte"] > lo) & (s["dte"] <= hi)
                    if np.any(bmask):
                        bm = _eval_subset(mp_fr[obj], ev_n, s["bid_european"], s["ask_european"], bmask, miv_fr[obj], com_fr)
                        bm.update({
                            "calib_date": d_t, "eval_date": d_next, "objective": obj,
                            "maturity_bin": bname, "calib_converged": bool(c_rec["converged"]),
                        })
                        mat_rows.append(bm)

    return oos_updates, matched_updates, mny_rows, mat_rows


def newey_west_dm(loss_a: np.ndarray, loss_b: np.ndarray, bandwidth: int = None):
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 15:
        return {"dm_stat": np.nan, "dm_stat_unadj": np.nan, "p_value": np.nan, "mean_d": np.nan, "se_d": np.nan, "n_obs": T, "bandwidth": 0}
    if bandwidth is None:
        bandwidth = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma_0 = float(np.mean(dc ** 2))
    lrv = gamma_0
    for lag in range(1, bandwidth + 1):
        gamma_k = float(np.mean(dc[lag:] * dc[:-lag]))
        lrv += 2.0 * (1.0 - lag / (bandwidth + 1.0)) * gamma_k
    if lrv <= 0.0:
        lrv = gamma_0
    se_d = math.sqrt(max(lrv / T, 1e-18))
    dm_stat = d_bar / se_d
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
        "bandwidth": int(bandwidth),
    }


def stationary_block_bootstrap_indices(n: int, mean_block_len: float, n_boot: int, rng: np.random.Generator):
    p_new = 1.0 / mean_block_len
    idx_mat = np.empty((n_boot, n), dtype=np.int32)
    cur = rng.integers(0, n, size=n_boot, dtype=np.int32)
    idx_mat[:, 0] = cur
    for t in range(1, n):
        restart = rng.random(size=n_boot) < p_new
        cur = np.where(restart, rng.integers(0, n, size=n_boot, dtype=np.int32), (cur + 1) % n)
        idx_mat[:, t] = cur
    return idx_mat


def _run_dm_suite(aligned_map, dm_metrics, bandwidths):
    rows = []
    for bw in bandwidths:
        bw_rows = []
        for mcol, mlabel in dm_metrics:
            for obj_a, obj_b in PAIRS:
                res = newey_west_dm(aligned_map[obj_a][mcol].to_numpy(), aligned_map[obj_b][mcol].to_numpy(), bandwidth=bw)
                bw_rows.append({
                    "metric": mcol, "metric_label": mlabel,
                    "obj_a": obj_a, "obj_b": obj_b,
                    "n_obs": res["n_obs"], "bandwidth": res["bandwidth"],
                    "mean_d": res["mean_d"], "se_d": res["se_d"],
                    "dm_stat": res["dm_stat"], "p_value_raw": res["p_value"],
                    "direction": f"{obj_a} better" if res["mean_d"] < 0 else f"{obj_b} better",
                })
        df_bw = pd.DataFrame(bw_rows)
        df_bw["p_value_holm"] = np.nan
        df_bw["significant_holm_5pct"] = False
        for mcol, grp in df_bw.groupby("metric"):
            rej, padj, _, _ = multipletests(grp["p_value_raw"].fillna(1.0).to_numpy(), alpha=0.05, method="holm")
            df_bw.loc[grp.index, "p_value_holm"] = padj
            df_bw.loc[grp.index, "significant_holm_5pct"] = rej
        rows.append(df_bw)
    return pd.concat(rows, ignore_index=True)


def _compute_boot_cis(aligned_map, n_boot=2000, mean_block=10.0, seed=20261129):
    rng = np.random.default_rng(seed)
    n_obs = len(next(iter(aligned_map.values())))
    boot_mat = stationary_block_bootstrap_indices(n_obs, mean_block, n_boot, rng)
    metrics = [
        "oos_dollar_rmse", "oos_iv_rmse", "oos_iv_mae", "oos_rel_rmse",
        "oos_spread_norm_rmse", "oos_bid_ask_coverage_pct",
        "oos_dollar_mse", "oos_iv_mse", "oos_spread_norm_mse",
        "oos_cir_iv_rmse",
    ]
    rows = []
    for mcol in metrics:
        for obj in OBJS:
            vals = aligned_map[obj][mcol].to_numpy(dtype=np.float64)
            b_means = np.nanmean(vals[boot_mat], axis=1)
            rows.append({
                "comparison": obj, "metric": mcol, "n_obs": int(np.sum(np.isfinite(vals))),
                "point_est": float(np.nanmean(vals)),
                "ci_low_95": float(np.quantile(b_means, 0.025)),
                "ci_high_95": float(np.quantile(b_means, 0.975)),
            })
        for obj_a, obj_b in PAIRS:
            va = aligned_map[obj_a][mcol].to_numpy(dtype=np.float64)
            vb = aligned_map[obj_b][mcol].to_numpy(dtype=np.float64)
            diff_b = np.nanmean(va[boot_mat] - vb[boot_mat], axis=1)
            rows.append({
                "comparison": f"{obj_a}_minus_{obj_b}", "metric": f"diff_{mcol}",
                "n_obs": int(np.sum(np.isfinite(va - vb))),
                "point_est": float(np.nanmean(va - vb)),
                "ci_low_95": float(np.quantile(diff_b, 0.025)),
                "ci_high_95": float(np.quantile(diff_b, 0.975)),
            })
    return pd.DataFrame(rows)


def _pooled_rmse(df, ss_col, n_col):
    tot_n = float(df[n_col].sum())
    if tot_n <= 0:
        return np.nan
    return math.sqrt(float(df[ss_col].sum()) / tot_n)


def _summarize_group(c_grp, o_grp):
    rec = {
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
        # In-sample metrics (common valid-IV mask)
        "is_dollar_rmse": float(c_grp["is_dollar_rmse"].mean()),
        "is_dollar_mse": float(c_grp["is_dollar_mse"].mean()),
        "is_pooled_dollar_rmse": _pooled_rmse(c_grp, "is_ss_dollar", "is_n_eval_price"),
        "is_dollar_mae": float(c_grp["is_dollar_mae"].mean()),
        "is_rel_rmse": float(c_grp["is_rel_rmse"].mean()),
        "is_pooled_rel_rmse": _pooled_rmse(c_grp, "is_ss_rel", "is_n_eval_price"),
        "is_iv_rmse": float(c_grp["is_iv_rmse"].mean()),
        "is_iv_mse": float(c_grp["is_iv_mse"].mean()),
        "is_pooled_iv_rmse": _pooled_rmse(c_grp, "is_ss_iv_common", "is_n_eval_iv"),
        "is_iv_rmse_raw": float(c_grp["is_iv_rmse_raw"].mean()),
        "is_iv_mae": float(c_grp["is_iv_mae"].mean()),
        "is_iv_fail_rate_pct": float(c_grp["is_iv_fail_rate_pct"].mean()),
        "is_spread_norm_rmse": float(c_grp["is_spread_norm_rmse"].mean()),
        "is_pooled_spread_norm_rmse": _pooled_rmse(c_grp, "is_ss_spread_norm", "is_n_eval_price"),
        "is_bid_ask_cov_pct": float(c_grp["is_bid_ask_coverage_pct"].mean()),
        # Next-day conditional pricing metrics (common valid-IV mask)
        "n_oos_1d_days": int(len(o_grp)),
        "oos_dollar_rmse": float(o_grp["oos_dollar_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_dollar_mse": float(o_grp["oos_dollar_mse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_sqrt_mean_dollar_mse": math.sqrt(float(o_grp["oos_dollar_mse"].mean())) if len(o_grp) > 0 else np.nan,
        "oos_pooled_dollar_rmse": _pooled_rmse(o_grp, "oos_ss_dollar", "oos_n_eval_price") if len(o_grp) > 0 else np.nan,
        "oos_dollar_mae": float(o_grp["oos_dollar_mae"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_rel_rmse": float(o_grp["oos_rel_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_pooled_rel_rmse": _pooled_rmse(o_grp, "oos_ss_rel", "oos_n_eval_price") if len(o_grp) > 0 else np.nan,
        "oos_iv_rmse": float(o_grp["oos_iv_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_iv_mse": float(o_grp["oos_iv_mse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_sqrt_mean_iv_mse": math.sqrt(float(o_grp["oos_iv_mse"].mean())) if len(o_grp) > 0 else np.nan,
        "oos_pooled_iv_rmse": _pooled_rmse(o_grp, "oos_ss_iv_common", "oos_n_eval_iv") if len(o_grp) > 0 else np.nan,
        "oos_iv_rmse_raw": float(o_grp["oos_iv_rmse_raw"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_iv_mae": float(o_grp["oos_iv_mae"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_iv_fail_rate_pct": float(o_grp["oos_iv_fail_rate_pct"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_spread_norm_rmse": float(o_grp["oos_spread_norm_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_spread_norm_mse": float(o_grp["oos_spread_norm_mse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_sqrt_mean_spread_mse": math.sqrt(float(o_grp["oos_spread_norm_mse"].mean())) if len(o_grp) > 0 else np.nan,
        "oos_pooled_spread_norm_rmse": _pooled_rmse(o_grp, "oos_ss_spread_norm", "oos_n_eval_price") if len(o_grp) > 0 else np.nan,
        "oos_bid_ask_cov_pct": float(o_grp["oos_bid_ask_coverage_pct"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_cir_dollar_rmse": float(o_grp["oos_cir_dollar_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_cir_iv_rmse": float(o_grp["oos_cir_iv_rmse"].mean()) if len(o_grp) > 0 else np.nan,
        "oos_cir_pooled_iv_rmse": _pooled_rmse(o_grp, "oos_cir_ss_iv_common", "oos_cir_n_eval_iv") if len(o_grp) > 0 else np.nan,
    }
    return rec


def run_all():
    t0_all = time.time()
    print("=" * 78)
    print("FINAL METHODOLOGICAL CORRECTIONS (NO PARAMETER RE-CALIBRATION)")
    print("=" * 78, flush=True)

    calib_df = pd.read_parquet(os.path.join(OUT_EMP, "empirical_calibration_panel_full.parquet"))
    oos_df = pd.read_parquet(os.path.join(OUT_OOS, "empirical_oos_panel_full.parquet"))
    matched_df = pd.read_parquet(os.path.join(OUT_OOS, "oos_matched_contracts_panel.parquet"))

    # Keep exact checksum of existing parameters to prove preservation
    p_cols = ["kappa", "theta_param", "sigma_v", "rho", "v0", "converged", "iterations", "loss", "feller_satisfied"]
    orig_params_copy = calib_df[p_cols].copy()
    orig_dollar_rmse = calib_df["is_dollar_rmse"].copy()

    # ------------------------------------------------------------------
    # STEP A: In-Sample Re-evaluation on Common Valid-IV Mask (2,978d)
    # ------------------------------------------------------------------
    print("\n[Step 1] Computing common valid-IV mask & failure rates for 2,978 in-sample days...", flush=True)
    t_is = time.time()
    is_tasks = [(yr, calib_df[calib_df["year"] == yr].copy()) for yr in range(2014, 2026)]
    is_update_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for yr, recs in ex.map(_reval_insample_year_worker, is_tasks):
            for d_str, obj, met in recs:
                is_update_map[(d_str, obj)] = met
            print(f"  In-sample {yr} complete ({len(recs)//4} days)", flush=True)

    # Apply updates to calib_df without touching parameters
    new_cols = {
        "is_n_eval_iv": [], "is_n_eval_iv_raw": [], "is_n_mkt_iv_valid": [],
        "is_n_model_iv_fail": [], "is_iv_fail_rate_pct": [],
        "is_n_iv_fail_on_valid_mkt": [], "is_iv_fail_on_valid_mkt_pct": [],
        "is_iv_rmse": [], "is_iv_mse": [], "is_iv_mae": [],
        "is_iv_rmse_raw": [], "is_iv_mae_raw": [],
        "is_dollar_mse": [], "is_rel_mse": [], "is_spread_norm_mse": [],
        "is_ss_dollar": [], "is_ss_rel": [], "is_ss_spread_norm": [], "is_ss_iv_common": [],
    }
    for _, row in calib_df.iterrows():
        m = is_update_map[(row["date"], row["objective"])]
        assert abs(m["dollar_rmse"] - row["is_dollar_rmse"]) < 1e-11, f"Dollar RMSE mismatch on {row['date']}!"
        new_cols["is_n_eval_iv"].append(m["n_eval_iv_common"])
        new_cols["is_n_eval_iv_raw"].append(m["n_eval_iv_raw"])
        new_cols["is_n_mkt_iv_valid"].append(m["n_mkt_iv_valid"])
        new_cols["is_n_model_iv_fail"].append(m["n_model_iv_fail"])
        new_cols["is_iv_fail_rate_pct"].append(m["iv_fail_rate_pct"])
        new_cols["is_n_iv_fail_on_valid_mkt"].append(m["n_iv_fail_on_valid_mkt"])
        new_cols["is_iv_fail_on_valid_mkt_pct"].append(m["iv_fail_on_valid_mkt_pct"])
        new_cols["is_iv_rmse"].append(m["iv_rmse"])
        new_cols["is_iv_mse"].append(m["iv_mse"])
        new_cols["is_iv_mae"].append(m["iv_mae"])
        new_cols["is_iv_rmse_raw"].append(m["iv_rmse_raw"])
        new_cols["is_iv_mae_raw"].append(m["iv_mae_raw"])
        new_cols["is_dollar_mse"].append(m["dollar_mse"])
        new_cols["is_rel_mse"].append(m["rel_mse"])
        new_cols["is_spread_norm_mse"].append(m["spread_norm_mse"])
        new_cols["is_ss_dollar"].append(m["ss_dollar"])
        new_cols["is_ss_rel"].append(m["ss_rel"])
        new_cols["is_ss_spread_norm"].append(m["ss_spread_norm"])
        new_cols["is_ss_iv_common"].append(m["ss_iv_common"])

    for k, v in new_cols.items():
        calib_df[k] = v

    assert calib_df[p_cols].equals(orig_params_copy), "Parameter columns mutated unexpectedly!"
    assert np.allclose(calib_df["is_dollar_rmse"], orig_dollar_rmse, atol=1e-13)
    calib_df.to_parquet(os.path.join(OUT_EMP, "empirical_calibration_panel_full.parquet"), index=False)
    calib_df.to_csv(os.path.join(OUT_EMP, "empirical_calibration_panel_full.csv"), index=False)
    print(f"  In-sample common-mask evaluation complete in {time.time()-t_is:.1f}s (0 zero-IV days? {int((calib_df['is_n_eval_iv']==0).sum())})", flush=True)

    # ------------------------------------------------------------------
    # STEP B: Next-Day Conditional Pricing Common Valid-IV Mask (2,977 pairs)
    # ------------------------------------------------------------------
    print("\n[Step 2] Computing common valid-IV mask & failure rates for 2,977 OOS pairs...", flush=True)
    t_oos = time.time()
    spy_df = pd.read_parquet(os.path.join(EXT_DIR, "spy_daily.parquet"))
    spy_df["date_str"] = pd.to_datetime(spy_df["date"]).dt.strftime("%Y-%m-%d")
    spy_dates_2014 = sorted(spy_df[spy_df["date_str"] >= "2014-01-01"]["date_str"].unique())
    cal_pos = {d: i for i, d in enumerate(spy_dates_2014)}

    # Load all cached surfaces & contractIDs
    surfaces_by_date, cids_by_date = {}, {}
    for year in range(2014, 2026):
        df_y = pd.read_parquet(os.path.join(CACHE_DIR, f"processed_{year}.parquet"))
        for d_str, grp in df_y.groupby("quote_date", sort=True):
            surfaces_by_date[d_str] = _surface_from_group(grp)
            cids_by_date[d_str] = set(grp["contractID"].astype(str))

    calib_lookup = {(r["date"], r["objective"]): r.to_dict() for _, r in calib_df.iterrows()}
    pair_df = oos_df[["calib_date", "eval_date", "trading_day_gap", "calendar_day_gap", "calib_regime", "eval_regime"]].drop_duplicates().sort_values("calib_date")
    pairs = [
        (r["calib_date"], r["eval_date"], int(r["trading_day_gap"]), int(r["calendar_day_gap"]),
         r["calib_regime"], r["eval_regime"], cids_by_date.get(r["calib_date"], set()))
        for _, r in pair_df.iterrows()
    ]

    # Audit missing/excluded transitions (37 skipped transitions across 40 excluded SPY calendar days)
    miss_rows = []
    for d_t, d_next, tr_gap, cal_gap, reg_t, reg_next, _ in pairs:
        if tr_gap != 1 and d_t in cal_pos and d_next in cal_pos:
            between = [spy_dates_2014[i] for i in range(cal_pos[d_t] + 1, cal_pos[d_next])]
            miss_rows.append({
                "calib_date": d_t, "next_calib_date": d_next,
                "trading_day_gap": tr_gap, "calendar_day_gap": cal_gap,
                "n_missing_spy_days_between": len(between),
                "missing_spy_dates_between": ";".join(between),
            })
    pd.DataFrame(miss_rows).to_csv(os.path.join(OUT_EMP, "missing_and_excluded_dates_audit.csv"), index=False)

    batch_size = max(1, (len(pairs) + 7) // 8)
    tasks = []
    for b_start in range(0, len(pairs), batch_size):
        p_b = pairs[b_start:b_start + batch_size]
        sub_s = {p[1]: surfaces_by_date[p[1]] for p in p_b}
        sub_c = {(p[0], o): calib_lookup[(p[0], o)] for p in p_b for o in OBJS}
        tasks.append((p_b, sub_s, sub_c))

    oos_map, matched_map, all_mny, all_mat = {}, {}, [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for o_up, m_up, mny_r, mat_r in ex.map(_reval_oos_batch_worker, tasks):
            for d_t, o, mf, mc in o_up:
                oos_map[(d_t, o)] = (mf, mc)
            for d_t, o, mm in m_up:
                matched_map[(d_t, o)] = mm
            all_mny.extend(mny_r)
            all_mat.extend(mat_r)

    # Free cached raw surface dict before bootstrap
    del surfaces_by_date, cids_by_date

    # Update empirical_oos_panel_full preserving parameter columns & matching existing dollar_rmse
    oos_upd = {
        "oos_n_eval_iv": [], "oos_n_eval_iv_raw": [], "oos_n_mkt_iv_valid": [],
        "oos_n_model_iv_fail": [], "oos_iv_fail_rate_pct": [],
        "oos_n_iv_fail_on_valid_mkt": [], "oos_iv_fail_on_valid_mkt_pct": [],
        "oos_iv_rmse": [], "oos_iv_mse": [], "oos_iv_mae": [],
        "oos_iv_rmse_raw": [], "oos_iv_mae_raw": [],
        "oos_dollar_mse": [], "oos_rel_mse": [], "oos_spread_norm_mse": [],
        "oos_ss_dollar": [], "oos_ss_rel": [], "oos_ss_spread_norm": [], "oos_ss_iv_common": [],
        "oos_cir_n_eval_iv": [], "oos_cir_n_eval_iv_raw": [],
        "oos_cir_n_model_iv_fail": [], "oos_cir_iv_fail_rate_pct": [],
        "oos_cir_iv_rmse": [], "oos_cir_iv_mse": [], "oos_cir_iv_mae": [], "oos_cir_ss_iv_common": [],
    }
    for _, row in oos_df.iterrows():
        mf, mc = oos_map[(row["calib_date"], row["objective"])]
        assert abs(mf["dollar_rmse"] - row["oos_dollar_rmse"]) < 1e-11
        oos_upd["oos_n_eval_iv"].append(mf["n_eval_iv_common"])
        oos_upd["oos_n_eval_iv_raw"].append(mf["n_eval_iv_raw"])
        oos_upd["oos_n_mkt_iv_valid"].append(mf["n_mkt_iv_valid"])
        oos_upd["oos_n_model_iv_fail"].append(mf["n_model_iv_fail"])
        oos_upd["oos_iv_fail_rate_pct"].append(mf["iv_fail_rate_pct"])
        oos_upd["oos_n_iv_fail_on_valid_mkt"].append(mf["n_iv_fail_on_valid_mkt"])
        oos_upd["oos_iv_fail_on_valid_mkt_pct"].append(mf["iv_fail_on_valid_mkt_pct"])
        oos_upd["oos_iv_rmse"].append(mf["iv_rmse"])
        oos_upd["oos_iv_mse"].append(mf["iv_mse"])
        oos_upd["oos_iv_mae"].append(mf["iv_mae"])
        oos_upd["oos_iv_rmse_raw"].append(mf["iv_rmse_raw"])
        oos_upd["oos_iv_mae_raw"].append(mf["iv_mae_raw"])
        oos_upd["oos_dollar_mse"].append(mf["dollar_mse"])
        oos_upd["oos_rel_mse"].append(mf["rel_mse"])
        oos_upd["oos_spread_norm_mse"].append(mf["spread_norm_mse"])
        oos_upd["oos_ss_dollar"].append(mf["ss_dollar"])
        oos_upd["oos_ss_rel"].append(mf["ss_rel"])
        oos_upd["oos_ss_spread_norm"].append(mf["ss_spread_norm"])
        oos_upd["oos_ss_iv_common"].append(mf["ss_iv_common"])

        oos_upd["oos_cir_n_eval_iv"].append(mc["n_eval_iv_common"])
        oos_upd["oos_cir_n_eval_iv_raw"].append(mc["n_eval_iv_raw"])
        oos_upd["oos_cir_n_model_iv_fail"].append(mc["n_model_iv_fail"])
        oos_upd["oos_cir_iv_fail_rate_pct"].append(mc["iv_fail_rate_pct"])
        oos_upd["oos_cir_iv_rmse"].append(mc["iv_rmse"])
        oos_upd["oos_cir_iv_mse"].append(mc["iv_mse"])
        oos_upd["oos_cir_iv_mae"].append(mc["iv_mae"])
        oos_upd["oos_cir_ss_iv_common"].append(mc["ss_iv_common"])

    for k, v in oos_upd.items():
        oos_df[k] = v

    oos_df.to_parquet(os.path.join(OUT_OOS, "empirical_oos_panel_full.parquet"), index=False)
    oos_df.to_csv(os.path.join(OUT_OOS, "empirical_oos_panel_full.csv"), index=False)

    # Update matched contracts panel
    mc_upd = {
        "oos_matched_n_eval_iv": [], "oos_matched_iv_rmse": [], "oos_matched_iv_mse": [],
        "oos_matched_iv_mae": [], "oos_matched_n_model_iv_fail": [], "oos_matched_iv_fail_rate_pct": [],
        "oos_matched_ss_iv_common": [], "oos_matched_ss_dollar": [],
    }
    for _, row in matched_df.iterrows():
        mm = matched_map[(row["calib_date"], row["objective"])]
        mc_upd["oos_matched_n_eval_iv"].append(mm["n_eval_iv_common"])
        mc_upd["oos_matched_iv_rmse"].append(mm["iv_rmse"])
        mc_upd["oos_matched_iv_mse"].append(mm["iv_mse"])
        mc_upd["oos_matched_iv_mae"].append(mm["iv_mae"])
        mc_upd["oos_matched_n_model_iv_fail"].append(mm["n_model_iv_fail"])
        mc_upd["oos_matched_iv_fail_rate_pct"].append(mm["iv_fail_rate_pct"])
        mc_upd["oos_matched_ss_iv_common"].append(mm["ss_iv_common"])
        mc_upd["oos_matched_ss_dollar"].append(mm["ss_dollar"])
    for k, v in mc_upd.items():
        matched_df[k] = v
    matched_df.to_parquet(os.path.join(OUT_OOS, "oos_matched_contracts_panel.parquet"), index=False)

    # Save moneyness & maturity binned panels and summaries (strict common valid-IV mask)
    df_mny = pd.DataFrame(all_mny)
    df_mny.to_parquet(os.path.join(OUT_OOS, "oos_moneyness_panel.parquet"), index=False)
    mny_sum = df_mny.groupby(["moneyness_bin", "objective"], as_index=False).agg(
        n_days=("calib_date", "nunique"),
        total_price_obs=("n_eval_price", "sum"),
        total_iv_obs_common=("n_eval_iv_common", "sum"),
        total_iv_obs_raw=("n_eval_iv_raw", "sum"),
        total_model_iv_fail=("n_model_iv_fail", "sum"),
        mean_iv_fail_rate_pct=("iv_fail_rate_pct", "mean"),
        mean_dollar_rmse=("dollar_rmse", "mean"),
        mean_dollar_mae=("dollar_mae", "mean"),
        mean_rel_rmse=("rel_rmse", "mean"),
        mean_iv_rmse=("iv_rmse", "mean"),
        mean_iv_mae=("iv_mae", "mean"),
        mean_spread_norm_rmse=("spread_norm_rmse", "mean"),
        mean_bid_ask_cov_pct=("bid_ask_coverage_pct", "mean"),
        ss_iv_common=("ss_iv_common", "sum"),
        ss_dollar=("ss_dollar", "sum"),
    )
    mny_sum["pooled_iv_rmse"] = np.sqrt(mny_sum["ss_iv_common"] / np.maximum(mny_sum["total_iv_obs_common"], 1))
    mny_sum["pooled_dollar_rmse"] = np.sqrt(mny_sum["ss_dollar"] / np.maximum(mny_sum["total_price_obs"], 1))
    mny_sum.to_csv(os.path.join(OUT_OOS, "oos_by_moneyness_summary.csv"), index=False)

    df_mat = pd.DataFrame(all_mat)
    df_mat.to_parquet(os.path.join(OUT_OOS, "oos_maturity_panel.parquet"), index=False)
    mat_sum = df_mat.groupby(["maturity_bin", "objective"], as_index=False).agg(
        n_days=("calib_date", "nunique"),
        total_price_obs=("n_eval_price", "sum"),
        total_iv_obs_common=("n_eval_iv_common", "sum"),
        total_iv_obs_raw=("n_eval_iv_raw", "sum"),
        total_model_iv_fail=("n_model_iv_fail", "sum"),
        mean_iv_fail_rate_pct=("iv_fail_rate_pct", "mean"),
        mean_dollar_rmse=("dollar_rmse", "mean"),
        mean_dollar_mae=("dollar_mae", "mean"),
        mean_rel_rmse=("rel_rmse", "mean"),
        mean_iv_rmse=("iv_rmse", "mean"),
        mean_iv_mae=("iv_mae", "mean"),
        mean_spread_norm_rmse=("spread_norm_rmse", "mean"),
        mean_bid_ask_cov_pct=("bid_ask_coverage_pct", "mean"),
        ss_iv_common=("ss_iv_common", "sum"),
        ss_dollar=("ss_dollar", "sum"),
    )
    mat_sum["pooled_iv_rmse"] = np.sqrt(mat_sum["ss_iv_common"] / np.maximum(mat_sum["total_iv_obs_common"], 1))
    mat_sum["pooled_dollar_rmse"] = np.sqrt(mat_sum["ss_dollar"] / np.maximum(mat_sum["total_price_obs"], 1))
    mat_sum.to_csv(os.path.join(OUT_OOS, "oos_by_maturity_summary.csv"), index=False)
    print(f"  OOS common-mask evaluation complete in {time.time()-t_oos:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP C: Summaries (Primary All-Attempts & Jointly Converged) + IV Failure Table
    # ------------------------------------------------------------------
    print("\n[Step 3] Recomputing summaries, IV failure report, DM tests, HAC sensitivity, & block bootstraps...", flush=True)
    strict_oos = oos_df[oos_df["is_strict_1d"]].copy()
    strict_matched = matched_df[matched_df["is_strict_1d"]].copy()

    # Jointly converged masks
    jc_calib_dates = set(calib_df.groupby("date")["converged"].all()[lambda s: s].index)
    jc_oos_dates = set(strict_oos.groupby("eval_date")["calib_converged"].all()[lambda s: s].index)
    calib_jc = calib_df[calib_df["date"].isin(jc_calib_dates)].copy()
    oos_jc = strict_oos[strict_oos["eval_date"].isin(jc_oos_dates)].copy()
    print(f"  Primary: calib={len(jc_calib_dates)|len(calib_df['date'].unique()) if False else calib_df['date'].nunique()} days, 1d OOS={strict_oos['eval_date'].nunique()} days")
    print(f"  Jointly Converged: calib={len(jc_calib_dates)} days, 1d OOS={len(jc_oos_dates)} days", flush=True)

    # Full, Regime, Annual (Primary)
    full_rows = []
    for obj in OBJS:
        rec = {"objective": obj}
        rec.update(_summarize_group(calib_df[calib_df["objective"] == obj], strict_oos[strict_oos["objective"] == obj]))
        full_rows.append(rec)
    df_full_sum = pd.DataFrame(full_rows)
    df_full_sum.to_csv(os.path.join(OUT_EMP, "empirical_full_summary.csv"), index=False)

    # Jointly converged full summary
    jc_rows = []
    for obj in OBJS:
        rec = {"specification": "jointly_converged", "objective": obj}
        rec.update(_summarize_group(calib_jc[calib_jc["objective"] == obj], oos_jc[oos_jc["objective"] == obj]))
        jc_rows.append(rec)
    df_jc_sum = pd.DataFrame(jc_rows)
    df_jc_sum.to_csv(os.path.join(OUT_EMP, "empirical_joint_converged_summary.csv"), index=False)

    reg_rows = []
    for reg in sorted(calib_df["regime"].unique()):
        for obj in OBJS:
            c_g = calib_df[(calib_df["regime"] == reg) & (calib_df["objective"] == obj)]
            o_cal_g = strict_oos[(strict_oos["calib_regime"] == reg) & (strict_oos["objective"] == obj)]
            o_ev_g = strict_oos[(strict_oos["eval_regime"] == reg) & (strict_oos["objective"] == obj)]
            rec = {"regime": reg, "objective": obj}
            rec.update(_summarize_group(c_g, o_cal_g))
            rec["n_oos_eval_regime_days"] = int(len(o_ev_g))
            rec["oos_eval_regime_dollar_rmse"] = float(o_ev_g["oos_dollar_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            rec["oos_eval_regime_iv_rmse"] = float(o_ev_g["oos_iv_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            rec["oos_eval_regime_spread_norm_rmse"] = float(o_ev_g["oos_spread_norm_rmse"].mean()) if len(o_ev_g) > 0 else np.nan
            reg_rows.append(rec)
    pd.DataFrame(reg_rows).to_csv(os.path.join(OUT_EMP, "empirical_regime_summary.csv"), index=False)

    ann_rows = []
    for yr in sorted(calib_df["year"].unique()):
        for obj in OBJS:
            c_g = calib_df[(calib_df["year"] == yr) & (calib_df["objective"] == obj)]
            o_g = strict_oos[(strict_oos["year"] == yr) & (strict_oos["objective"] == obj)]
            rec = {"year": int(yr), "objective": obj}
            rec.update(_summarize_group(c_g, o_g))
            ann_rows.append(rec)
    pd.DataFrame(ann_rows).to_csv(os.path.join(OUT_EMP, "empirical_annual_summary.csv"), index=False)

    # IV Inversion Failure Summary Table
    iv_fail_rows = []
    for obj in OBJS:
        c_g = calib_df[calib_df["objective"] == obj]
        o_g = strict_oos[strict_oos["objective"] == obj]
        m_g = strict_matched[strict_matched["objective"] == obj]
        iv_fail_rows.append({
            "objective": obj,
            "is_days": len(c_g),
            "is_total_contracts": int(c_g["is_n_eval_price"].sum()),
            "is_mkt_iv_valid": int(c_g["is_n_mkt_iv_valid"].sum()),
            "is_model_iv_fail_total": int(c_g["is_n_model_iv_fail"].sum()),
            "is_model_iv_fail_rate_pct": 100.0 * float(c_g["is_n_model_iv_fail"].sum()) / float(c_g["is_n_eval_price"].sum()),
            "is_fail_on_valid_mkt": int(c_g["is_n_iv_fail_on_valid_mkt"].sum()),
            "is_common_valid_iv_total": int(c_g["is_n_eval_iv"].sum()),
            "is_common_valid_iv_pct": 100.0 * float(c_g["is_n_eval_iv"].sum()) / float(c_g["is_n_eval_price"].sum()),
            "oos_1d_days": len(o_g),
            "oos_total_contracts": int(o_g["oos_n_eval_price"].sum()),
            "oos_mkt_iv_valid": int(o_g["oos_n_mkt_iv_valid"].sum()),
            "oos_model_iv_fail_total": int(o_g["oos_n_model_iv_fail"].sum()),
            "oos_model_iv_fail_rate_pct": 100.0 * float(o_g["oos_n_model_iv_fail"].sum()) / float(o_g["oos_n_eval_price"].sum()),
            "oos_fail_on_valid_mkt": int(o_g["oos_n_iv_fail_on_valid_mkt"].sum()),
            "oos_common_valid_iv_total": int(o_g["oos_n_eval_iv"].sum()),
            "oos_common_valid_iv_pct": 100.0 * float(o_g["oos_n_eval_iv"].sum()) / float(o_g["oos_n_eval_price"].sum()),
            "oos_cir_model_iv_fail_total": int(o_g["oos_cir_n_model_iv_fail"].sum()),
            "oos_cir_model_iv_fail_rate_pct": 100.0 * float(o_g["oos_cir_n_model_iv_fail"].sum()) / float(o_g["oos_n_eval_price"].sum()),
            "oos_cir_common_valid_iv_total": int(o_g["oos_cir_n_eval_iv"].sum()),
            "oos_matched_total_contracts": int(m_g["oos_matched_n_eval_price"].sum()),
            "oos_matched_model_iv_fail_total": int(m_g["oos_matched_n_model_iv_fail"].sum()),
            "oos_matched_common_valid_iv_total": int(m_g["oos_matched_n_eval_iv"].sum()),
        })
    pd.DataFrame(iv_fail_rows).to_csv(os.path.join(OUT_EMP, "iv_inversion_failure_summary.csv"), index=False)

    # Mean Daily RMSE vs Pooled RMSE vs Mean Daily MSE comparison CSV
    cmp_rows = []
    for spec_name, df_s in [("All_Attempts_N2940", df_full_sum), ("Jointly_Converged_N1872", df_jc_sum)]:
        for _, r in df_s.iterrows():
            cmp_rows.append({
                "specification": spec_name,
                "objective": r["objective"],
                "n_oos_1d_days": int(r["n_oos_1d_days"]),
                "oos_mean_daily_dollar_rmse": r["oos_dollar_rmse"],
                "oos_sqrt_mean_daily_dollar_mse": r["oos_sqrt_mean_dollar_mse"],
                "oos_pooled_dollar_rmse": r["oos_pooled_dollar_rmse"],
                "oos_mean_daily_dollar_mse": r["oos_dollar_mse"],
                "oos_mean_daily_iv_rmse": r["oos_iv_rmse"],
                "oos_sqrt_mean_daily_iv_mse": r["oos_sqrt_mean_iv_mse"],
                "oos_pooled_iv_rmse": r["oos_pooled_iv_rmse"],
                "oos_mean_daily_iv_mse": r["oos_iv_mse"],
                "oos_mean_daily_iv_mae": r["oos_iv_mae"],
                "oos_mean_daily_spread_rmse": r["oos_spread_norm_rmse"],
                "oos_sqrt_mean_daily_spread_mse": r["oos_sqrt_mean_spread_mse"],
                "oos_pooled_spread_rmse": r["oos_pooled_spread_norm_rmse"],
                "oos_mean_daily_spread_mse": r["oos_spread_norm_mse"],
            })
    pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT_EMP, "rmse_mse_comparison.csv"), index=False)

    # Alignment helper
    def _build_aligned(oos_sub, matched_sub=None):
        cdates = sorted(set.intersection(*[set(oos_sub[oos_sub["objective"] == o]["eval_date"]) for o in OBJS]))
        amap = {}
        for o in OBJS:
            sub = oos_sub[(oos_sub["objective"] == o) & (oos_sub["eval_date"].isin(cdates))].sort_values("eval_date").reset_index(drop=True)
            sub["oos_cir_iv_mse"] = sub["oos_cir_iv_rmse"] ** 2
            if matched_sub is not None:
                m_sub = matched_sub[(matched_sub["objective"] == o) & (matched_sub["eval_date"].isin(cdates))].sort_values("eval_date").reset_index(drop=True)
                sub["oos_matched_iv_mse"] = m_sub["oos_matched_iv_rmse"] ** 2
                sub["oos_matched_dollar_mse"] = m_sub["oos_matched_dollar_rmse"] ** 2
                sub["oos_matched_iv_mae"] = m_sub["oos_matched_iv_mae"]
            amap[o] = sub
        return cdates, amap

    dm_metrics_primary = [
        ("oos_dollar_mse", "Dollar MSE"),
        ("oos_iv_mse", "IV MSE (Common Mask)"),
        ("oos_rel_mse", "Relative MSE"),
        ("oos_spread_norm_mse", "Spread-Norm MSE"),
        ("oos_dollar_mae", "Dollar MAE"),
        ("oos_iv_mae", "IV MAE (Common Mask)"),
        ("oos_cir_iv_mse", "CIR v0 IV MSE (Common Mask)"),
        ("oos_matched_iv_mse", "Matched Contract IV MSE (Common Mask)"),
    ]
    dm_metrics_core6 = dm_metrics_primary[:6]

    c_dates_all, aligned_all = _build_aligned(strict_oos, strict_matched)
    bw_auto_all = int(math.floor(4.0 * ((len(c_dates_all) / 100.0) ** (2.0 / 9.0))))
    df_dm_primary = _run_dm_suite(aligned_all, dm_metrics_primary, bandwidths=[bw_auto_all])
    df_dm_primary.to_csv(os.path.join(OUT_STAT, "dm_test_results.csv"), index=False)
    df_dm_primary.to_csv(os.path.join(OUT_STAT, "holm_adjusted_tests_empirical.csv"), index=False)

    # Bandwidth sensitivity across [0, 4, 8, 12, 16, 20] on core 6 metrics (Primary + Jointly Converged)
    df_bw_pri = _run_dm_suite(aligned_all, dm_metrics_core6, bandwidths=[0, 4, 8, 12, 16, 20])
    df_bw_pri.insert(0, "specification", "all_attempts")

    c_dates_jc, aligned_jc = _build_aligned(oos_jc, strict_matched[strict_matched["eval_date"].isin(jc_oos_dates)])
    bw_auto_jc = int(math.floor(4.0 * ((len(c_dates_jc) / 100.0) ** (2.0 / 9.0))))
    df_dm_jc = _run_dm_suite(aligned_jc, dm_metrics_primary, bandwidths=[bw_auto_jc])
    df_dm_jc.to_csv(os.path.join(OUT_STAT, "joint_converged_dm_test_results.csv"), index=False)

    df_bw_jc = _run_dm_suite(aligned_jc, dm_metrics_core6, bandwidths=[0, 4, 8, 12, 16, 20])
    df_bw_jc.insert(0, "specification", "jointly_converged")
    pd.concat([df_bw_pri, df_bw_jc], ignore_index=True).to_csv(os.path.join(OUT_STAT, "dm_bandwidth_sensitivity.csv"), index=False)

    # Stationary Block Bootstraps (Primary & Jointly Converged)
    df_boot_pri = _compute_boot_cis(aligned_all, n_boot=2000, mean_block=10.0, seed=20261129)
    df_boot_pri.insert(0, "scope", "full_sample")
    df_boot_pri.to_csv(os.path.join(OUT_STAT, "empirical_block_bootstrap_cis.csv"), index=False)

    df_boot_jc = _compute_boot_cis(aligned_jc, n_boot=2000, mean_block=10.0, seed=20261129)
    df_boot_jc.insert(0, "scope", "jointly_converged")
    df_boot_jc.to_csv(os.path.join(OUT_STAT, "joint_converged_block_bootstrap_cis.csv"), index=False)

    # Regime-specific paired block bootstrap comparisons (updated with common-mask IV RMSE)
    rng = np.random.default_rng(20261129)
    reg_boot_rows = []
    for reg in sorted(strict_oos["calib_regime"].unique()):
        reg_dates = sorted(set.intersection(*[
            set(strict_oos[(strict_oos["objective"] == o) & (strict_oos["calib_regime"] == reg)]["eval_date"])
            for o in OBJS
        ]))
        if len(reg_dates) < 5:
            continue
        r_al = {
            o: strict_oos[(strict_oos["objective"] == o) & (strict_oos["eval_date"].isin(reg_dates))].sort_values("eval_date").reset_index(drop=True)
            for o in OBJS
        }
        rb_idx = stationary_block_bootstrap_indices(len(reg_dates), mean_block_len=min(5.0, max(2.0, len(reg_dates) / 5.0)), n_boot=2000, rng=rng)
        for mcol in ["oos_dollar_rmse", "oos_iv_rmse", "oos_iv_mae", "oos_spread_norm_rmse"]:
            for obj_a, obj_b in PAIRS:
                va = r_al[obj_a][mcol].to_numpy(dtype=np.float64)
                vb = r_al[obj_b][mcol].to_numpy(dtype=np.float64)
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

    print(f"\nALL CORRECTIONS COMPLETE IN {time.time()-t0_all:.1f}s")
    print("\n--- Primary Common-Mask 1d OOS Summary (N=2,940) ---")
    print(df_full_sum[["objective", "oos_dollar_rmse", "oos_pooled_dollar_rmse", "oos_iv_rmse", "oos_pooled_iv_rmse", "oos_iv_mae", "oos_iv_fail_rate_pct", "oos_cir_iv_rmse"]].to_string(index=False))
    print("\n--- Jointly Converged Common-Mask 1d OOS Summary (N=1,872) ---")
    print(df_jc_sum[["objective", "oos_dollar_rmse", "oos_pooled_dollar_rmse", "oos_iv_rmse", "oos_pooled_iv_rmse", "oos_iv_mae", "oos_iv_fail_rate_pct", "oos_cir_iv_rmse"]].to_string(index=False))


if __name__ == "__main__":
    run_all()
