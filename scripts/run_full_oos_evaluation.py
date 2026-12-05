"""
Stage C: Genuine Chronological One-Day-Ahead Out-of-Sample Evaluation (2014-2025).

For every consecutive trading date pair (t, t+1) where both dates exist on the official
SPY trading calendar with trading_day_gap == 1 (strictly no bridging across missing JSON dates):
  1. Takes frozen calibrated parameters Theta_t from date t for each of the 4 objectives.
  2. Evaluates Theta_t on date t+1's clean European option surface (spot S_{t+1}, rate r_{t+1},
     div_yield q_{t+1}, updated tau_{t+1}) under two causal specifications:
       - Primary ('frozen'): carries v0_t forward unchanged.
       - Secondary ('cir_prop'): propagates v0 via causal CIR conditional expectation
         v0_{t+1|t} = theta_t + (v0_t - theta_t) * exp(-kappa_t * dt_calendar).
  3. Separately evaluates the matched-contract subset (contractID observed on both date t and t+1).
  4. Aggregates OOS error metrics overall, by regime (both calibration-date and evaluation-date regime),
     by calendar year, by moneyness bin, and by maturity bin.

Outputs:
  results/final_research/out_of_sample/empirical_oos_panel_full.parquet
  results/final_research/out_of_sample/empirical_oos_panel_full.csv
  results/final_research/out_of_sample/oos_matched_contracts_panel.parquet
  results/final_research/out_of_sample/oos_by_moneyness_summary.csv
  results/final_research/out_of_sample/oos_by_maturity_summary.csv
"""
import os
import sys
import time
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.calibration.fast_engine import FastSurfaceEvaluator, ACTIVE_OBJECTIVES, bs_iv_array

EXT_DIR = os.path.join(PROJECT_ROOT, "data", "external_clean")
CACHE_DIR = os.path.join(PROJECT_ROOT, "results", "final_research", "checkpoints", "processed_surfaces")
OUT_BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
OUT_EMP = os.path.join(OUT_BASE, "empirical")
OUT_OOS = os.path.join(OUT_BASE, "out_of_sample")
os.makedirs(OUT_OOS, exist_ok=True)


def _eval_subset_metrics(model_p: np.ndarray, ev: FastSurfaceEvaluator, bid_eu: np.ndarray, ask_eu: np.ndarray, mask: np.ndarray, model_ivs: np.ndarray):
    n_p = int(np.sum(mask))
    if n_p == 0:
        return {
            "n_eval_price": 0, "n_eval_iv": 0,
            "dollar_rmse": np.nan, "dollar_mae": np.nan, "rel_rmse": np.nan,
            "iv_rmse": np.nan, "iv_mae": np.nan,
            "spread_norm_rmse": np.nan, "spread_norm_mae": np.nan, "bid_ask_coverage_pct": np.nan,
        }
    mp = model_p[mask]
    mk = ev.market_prices[mask]
    sp = ev.bid_ask_spreads[mask]
    err = mp - mk
    dollar_rmse = float(np.sqrt(np.mean(err ** 2)))
    dollar_mae = float(np.mean(np.abs(err)))
    rel_rmse = float(np.sqrt(np.mean((err / np.maximum(np.abs(mk), 0.01)) ** 2)))
    sn_err = err / sp
    sn_rmse = float(np.sqrt(np.mean(sn_err ** 2)))
    sn_mae = float(np.mean(np.abs(sn_err)))
    cov = float(np.mean((mp >= bid_eu[mask]) & (mp <= ask_eu[mask]))) * 100.0

    v_iv = np.isfinite(model_ivs[mask]) & np.isfinite(ev.market_ivs_eu[mask])
    n_iv = int(np.sum(v_iv))
    if n_iv > 0:
        iv_d = model_ivs[mask][v_iv] - ev.market_ivs_eu[mask][v_iv]
        iv_rmse = float(np.sqrt(np.mean(iv_d ** 2)))
        iv_mae = float(np.mean(np.abs(iv_d)))
    else:
        iv_rmse, iv_mae = np.nan, np.nan

    return {
        "n_eval_price": n_p, "n_eval_iv": n_iv,
        "dollar_rmse": dollar_rmse, "dollar_mae": dollar_mae, "rel_rmse": rel_rmse,
        "iv_rmse": iv_rmse, "iv_mae": iv_mae,
        "spread_norm_rmse": sn_rmse, "spread_norm_mae": sn_mae, "bid_ask_coverage_pct": cov,
    }


def _evaluate_oos_year_pair_batch(task_tuple):
    """Evaluate a batch of OOS (t -> t+1) pairs within/across cached surface dicts."""
    (pairs_batch, surfaces_by_date, calib_lookup) = task_tuple

    oos_rows = []
    matched_rows = []
    mny_rows = []
    mat_rows = []

    mny_bins = [
        ("Deep_OTM_Put_<0.90", -np.inf, 0.90),
        ("OTM_Put_0.90_0.97", 0.90, 0.97),
        ("ATM_0.97_1.03", 0.97, 1.03),
        ("OTM_Call_1.03_1.10", 1.03, 1.10),
        ("Deep_OTM_Call_>1.10", 1.10, np.inf),
    ]
    mat_bins = [
        ("Short_7_30d", 0.0, 30.0),
        ("Medium_31_90d", 30.0, 90.0),
        ("Long_91_180d", 90.0, 180.0),
        ("VeryLong_181_365d", 180.0, 400.0),
    ]

    for item in pairs_batch:
        d_t, d_next, tr_gap, cal_gap, reg_t, reg_next, cids_t = item
        surf_next = surfaces_by_date[d_next]

        S0_n = float(surf_next["spot"][0])
        strikes_n = surf_next["strike"]
        taus_n = surf_next["tau"]
        dte_n = surf_next["dte"]
        mny_n = surf_next["moneyness"]
        mid_eu_n = surf_next["mid_european"]
        bid_eu_n = surf_next["bid_european"]
        ask_eu_n = surf_next["ask_european"]
        rates_n = surf_next["rate"]
        divs_n = surf_next["div_yield"]
        is_call_n = surf_next["is_call"]
        spreads_n = surf_next["spread"]
        iv_eu_n = surf_next["iv_european"]
        prov_iv_n = surf_next["implied_volatility"]
        cids_n = surf_next["contractID"]

        ev_n = FastSurfaceEvaluator(
            S0=S0_n, strikes=strikes_n, maturities=taus_n,
            market_prices_eu=mid_eu_n, rates=rates_n, dividends=divs_n,
            is_call=is_call_n, bid_ask_spreads=spreads_n,
            market_ivs_eu=iv_eu_n, provider_ivs=prov_iv_n, n_quad=64,
        )

        # Matched contracts mask (contractID observed on both date t and t+1)
        matched_mask = np.isin(cids_n, list(cids_t)) if len(cids_t) > 0 else np.zeros(ev_n.N, dtype=bool)
        dt_yr = cal_gap / 365.0

        for obj in ACTIVE_OBJECTIVES:
            c_rec = calib_lookup.get((d_t, obj))
            if c_rec is None or not np.isfinite(c_rec["kappa"]):
                continue

            th_frozen = np.array([
                c_rec["kappa"], c_rec["theta_param"], c_rec["sigma_v"],
                c_rec["rho"], c_rec["v0"]
            ], dtype=np.float64)

            # Frozen parameters evaluation
            mp_frozen = np.maximum(ev_n.compute_model_prices(th_frozen), 0.0)
            mivs_frozen = bs_iv_array(mp_frozen, S0_n, strikes_n, taus_n, rates_n, divs_n, is_call_n)
            met_frozen = _eval_subset_metrics(mp_frozen, ev_n, bid_eu_n, ask_eu_n, np.ones(ev_n.N, dtype=bool), mivs_frozen)

            # CIR-propagated v0 evaluation (strictly causal: E^Q[v_{t+dt} | F_t])
            v0_cir = th_frozen[1] + (th_frozen[4] - th_frozen[1]) * math.exp(-th_frozen[0] * dt_yr)
            v0_cir = float(np.clip(v0_cir, 1e-4, 1.5))
            th_cir = th_frozen.copy()
            th_cir[4] = v0_cir
            mp_cir = np.maximum(ev_n.compute_model_prices(th_cir), 0.0)
            mivs_cir = bs_iv_array(mp_cir, S0_n, strikes_n, taus_n, rates_n, divs_n, is_call_n)
            met_cir = _eval_subset_metrics(mp_cir, ev_n, bid_eu_n, ask_eu_n, np.ones(ev_n.N, dtype=bool), mivs_cir)

            base_info = {
                "calib_date": d_t,
                "eval_date": d_next,
                "year": int(d_next[:4]),
                "trading_day_gap": int(tr_gap),
                "calendar_day_gap": int(cal_gap),
                "is_strict_1d": bool(tr_gap == 1),
                "calib_regime": reg_t,
                "eval_regime": reg_next,
                "objective": obj,
                "calib_converged": bool(c_rec["converged"]),
                "v0_frozen": float(th_frozen[4]),
                "v0_cir_prop": float(v0_cir),
            }

            row_oos = dict(base_info)
            for k, v in met_frozen.items():
                row_oos[f"oos_{k}"] = v
            for k, v in met_cir.items():
                row_oos[f"oos_cir_{k}"] = v
            oos_rows.append(row_oos)

            # Matched contracts evaluation
            if np.any(matched_mask):
                met_match = _eval_subset_metrics(mp_frozen, ev_n, bid_eu_n, ask_eu_n, matched_mask, mivs_frozen)
                row_m = dict(base_info)
                for k, v in met_match.items():
                    row_m[f"oos_matched_{k}"] = v
                matched_rows.append(row_m)

            # Stratified bins (only accumulate for strict 1-day-ahead pairs to save space)
            if tr_gap == 1:
                for bname, lo, hi in mny_bins:
                    bmask = (mny_n >= lo) & (mny_n < hi) if np.isfinite(hi) else (mny_n >= lo)
                    if np.any(bmask):
                        bm = _eval_subset_metrics(mp_frozen, ev_n, bid_eu_n, ask_eu_n, bmask, mivs_frozen)
                        bm.update({"calib_date": d_t, "eval_date": d_next, "objective": obj, "moneyness_bin": bname, "calib_converged": bool(c_rec["converged"])})
                        mny_rows.append(bm)
                for bname, lo, hi in mat_bins:
                    bmask = (dte_n > lo) & (dte_n <= hi)
                    if np.any(bmask):
                        bm = _eval_subset_metrics(mp_frozen, ev_n, bid_eu_n, ask_eu_n, bmask, mivs_frozen)
                        bm.update({"calib_date": d_t, "eval_date": d_next, "objective": obj, "maturity_bin": bname, "calib_converged": bool(c_rec["converged"])})
                        mat_rows.append(bm)

    return oos_rows, matched_rows, mny_rows, mat_rows


def run_oos_evaluation(workers: int = 8):
    t0 = time.time()
    print("=" * 75)
    print("GENUINE 1-DAY-AHEAD OUT-OF-SAMPLE PRICING EVALUATION (2014-2025)")
    print("=" * 75, flush=True)

    calib_df = pd.read_parquet(os.path.join(OUT_EMP, "empirical_calibration_panel_full.parquet"))
    reg_panel = pd.read_parquet(os.path.join(OUT_EMP, "regime_classification_panel_full.parquet"))
    date_to_regime = dict(zip(reg_panel["date"], reg_panel["regime"]))

    # Official SPY calendar (2014-2025)
    spy_df = pd.read_parquet(os.path.join(EXT_DIR, "spy_daily.parquet"))
    spy_df["date_str"] = pd.to_datetime(spy_df["date"]).dt.strftime("%Y-%m-%d")
    spy_cal = sorted(spy_df[spy_df["date_str"] >= "2014-01-01"]["date_str"].unique())
    cal_pos = {d: i for i, d in enumerate(spy_cal)}

    calib_dates = sorted(calib_df["date"].unique())
    calib_lookup = {}
    for rec in calib_df.to_dict("records"):
        calib_lookup[(rec["date"], rec["objective"])] = rec

    # Load all cached surfaces once per year (memory-safe: only keep needed columns)
    needed_cols = [
        "quote_date", "contractID", "dte", "tau", "strike", "option_type", "spot",
        "moneyness", "rate", "div_yield", "spread", "implied_volatility",
        "mid_european", "bid_european", "ask_european", "iv_european"
    ]
    surfaces_by_date = {}
    cids_by_date = {}
    for year in range(2014, 2026):
        p = os.path.join(CACHE_DIR, f"processed_{year}.parquet")
        if not os.path.exists(p):
            continue
        df_y = pd.read_parquet(p, columns=needed_cols)
        for d_str, grp in df_y.groupby("quote_date", sort=False):
            surfaces_by_date[d_str] = {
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
            cids_by_date[d_str] = set(grp["contractID"].astype(str))
        print(f"  Loaded cached surfaces for {year} ({len(surfaces_by_date)} total dates)", flush=True)

    # Build consecutive pairs
    pairs = []
    for i in range(len(calib_dates) - 1):
        d_t = calib_dates[i]
        d_next = calib_dates[i + 1]
        if d_t in cal_pos and d_next in cal_pos:
            tr_gap = cal_pos[d_next] - cal_pos[d_t]
        else:
            tr_gap = -1
        cal_gap = (pd.Timestamp(d_next) - pd.Timestamp(d_t)).days
        pairs.append((
            d_t, d_next, tr_gap, cal_gap,
            date_to_regime.get(d_t, "Unknown"),
            date_to_regime.get(d_next, "Unknown"),
            cids_by_date.get(d_t, set()),
        ))

    n_strict = sum(1 for p in pairs if p[2] == 1)
    print(f"Total consecutive pairs: {len(pairs)} | Strictly 1-trading-day-ahead: {n_strict} | Bridged gaps (>1d): {len(pairs)-n_strict}", flush=True)

    # Process in chunks on workers (pass only the relevant subset of surfaces per chunk to minimize IPC pickle size!)
    batch_size = max(1, (len(pairs) + workers - 1) // workers)
    tasks = []
    for b_start in range(0, len(pairs), batch_size):
        p_batch = pairs[b_start:b_start + batch_size]
        sub_surf = {p[1]: surfaces_by_date[p[1]] for p in p_batch}
        sub_cal = {}
        for p in p_batch:
            for obj in ACTIVE_OBJECTIVES:
                if (p[0], obj) in calib_lookup:
                    sub_cal[(p[0], obj)] = calib_lookup[(p[0], obj)]
        tasks.append((p_batch, sub_surf, sub_cal))

    all_oos, all_matched, all_mny, all_mat = [], [], [], []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for o_r, m_r, mny_r, mat_r in ex.map(_evaluate_oos_year_pair_batch, tasks):
                all_oos.extend(o_r)
                all_matched.extend(m_r)
                all_mny.extend(mny_r)
                all_mat.extend(mat_r)
    else:
        for t in tasks:
            o_r, m_r, mny_r, mat_r = _evaluate_oos_year_pair_batch(t)
            all_oos.extend(o_r)
            all_matched.extend(m_r)
            all_mny.extend(mny_r)
            all_mat.extend(mat_r)

    df_oos = pd.DataFrame(all_oos).sort_values(["calib_date", "objective"]).reset_index(drop=True)
    df_oos.to_parquet(os.path.join(OUT_OOS, "empirical_oos_panel_full.parquet"), index=False)
    df_oos.to_csv(os.path.join(OUT_OOS, "empirical_oos_panel_full.csv"), index=False)

    df_matched = pd.DataFrame(all_matched).sort_values(["calib_date", "objective"]).reset_index(drop=True)
    df_matched.to_parquet(os.path.join(OUT_OOS, "oos_matched_contracts_panel.parquet"), index=False)

    # Save moneyness & maturity binned panels and summaries
    df_mny = pd.DataFrame(all_mny)
    df_mny.to_parquet(os.path.join(OUT_OOS, "oos_moneyness_panel.parquet"), index=False)
    mny_sum = df_mny.groupby(["moneyness_bin", "objective"], as_index=False).agg(
        n_days=("calib_date", "nunique"),
        total_price_obs=("n_eval_price", "sum"),
        total_iv_obs=("n_eval_iv", "sum"),
        mean_dollar_rmse=("dollar_rmse", "mean"),
        mean_dollar_mae=("dollar_mae", "mean"),
        mean_rel_rmse=("rel_rmse", "mean"),
        mean_iv_rmse=("iv_rmse", "mean"),
        mean_spread_norm_rmse=("spread_norm_rmse", "mean"),
        mean_bid_ask_cov_pct=("bid_ask_coverage_pct", "mean"),
    )
    mny_sum.to_csv(os.path.join(OUT_OOS, "oos_by_moneyness_summary.csv"), index=False)

    df_mat = pd.DataFrame(all_mat)
    df_mat.to_parquet(os.path.join(OUT_OOS, "oos_maturity_panel.parquet"), index=False)
    mat_sum = df_mat.groupby(["maturity_bin", "objective"], as_index=False).agg(
        n_days=("calib_date", "nunique"),
        total_price_obs=("n_eval_price", "sum"),
        total_iv_obs=("n_eval_iv", "sum"),
        mean_dollar_rmse=("dollar_rmse", "mean"),
        mean_dollar_mae=("dollar_mae", "mean"),
        mean_rel_rmse=("rel_rmse", "mean"),
        mean_iv_rmse=("iv_rmse", "mean"),
        mean_spread_norm_rmse=("spread_norm_rmse", "mean"),
        mean_bid_ask_cov_pct=("bid_ask_coverage_pct", "mean"),
    )
    mat_sum.to_csv(os.path.join(OUT_OOS, "oos_by_maturity_summary.csv"), index=False)

    strict = df_oos[df_oos["is_strict_1d"]]
    print(f"\nOOS Evaluation Complete in {time.time()-t0:.1f}s")
    print(strict.groupby("objective")[["oos_dollar_rmse", "oos_iv_rmse", "oos_spread_norm_rmse", "oos_bid_ask_coverage_pct", "oos_cir_iv_rmse"]].mean().round(5).to_string())


if __name__ == "__main__":
    run_oos_evaluation(workers=8)
