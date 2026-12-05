"""
Stage B: Full 12-Year Empirical Heston Calibration (2014-2025) across 4 Retained Objectives.

Uses cached preprocessed European option surfaces (results/final_research/checkpoints/processed_surfaces/)
and parallelizes daily calibration across CPU workers with per-year checkpointing.

Initialization policy (fair, bias-free comparison):
  Common deterministic cold-start DEFAULT_INITIAL_GUESS = [1.5, 0.04, 0.3, -0.7, 0.04]
  applied identically to L1_dollar, L2_relative, L3_vega, and L5_spread on every date.

Records all calibration parameters, convergence status (including failures), Jacobian
& Gauss-Newton Hessian diagnostics (both unscaled and parameter-unit scaled), boundary hits,
Feller diagnostics, and common in-sample evaluation metrics.

Outputs:
  results/final_research/empirical/empirical_calibration_panel_full.parquet
  results/final_research/empirical/empirical_calibration_panel_full.csv
  results/final_research/calibration_diagnostics.csv
"""
import os
import sys
import time
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.calibration.fast_engine import FastSurfaceEvaluator, ACTIVE_OBJECTIVES
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.analysis.regime_classifier_10 import build_10regime_panel
from src.utils.constants import (
    DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS, check_feller_condition
)

EXT_DIR = os.path.join(PROJECT_ROOT, "data", "external_clean")
CACHE_DIR = os.path.join(PROJECT_ROOT, "results", "final_research", "checkpoints", "processed_surfaces")
CKPT_DIR = os.path.join(PROJECT_ROOT, "results", "final_research", "checkpoints", "empirical_calib")
OUT_BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
OUT_EMP = os.path.join(OUT_BASE, "empirical")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_EMP, exist_ok=True)


class _FastLMAdapter:
    def __init__(self, evaluator: FastSurfaceEvaluator, obj_name: str):
        self._ev = evaluator
        self._obj_name = obj_name
        self.N = evaluator.N

    def evaluate(self, theta: np.ndarray):
        return self._ev.evaluate_objective(theta, self._obj_name)


def _calibrate_day_worker(task_tuple):
    """Calibrate one eligible trading day across all 4 retained objectives."""
    (date_str, df_day_dict, regime, vix_close, n_quad, max_iter) = task_tuple

    S0 = float(df_day_dict["spot"][0])
    strikes = df_day_dict["strike"]
    maturities = df_day_dict["tau"]
    market_prices_eu = df_day_dict["mid_european"]
    bid_eu = df_day_dict["bid_european"]
    ask_eu = df_day_dict["ask_european"]
    rates = df_day_dict["rate"]
    dividends = df_day_dict["div_yield"]
    is_call = df_day_dict["is_call"]
    spreads = df_day_dict["spread"]
    iv_eu = df_day_dict["iv_european"]
    prov_ivs = df_day_dict["implied_volatility"]
    n_maturities = int(df_day_dict["n_maturities"])

    ev = FastSurfaceEvaluator(
        S0=S0,
        strikes=strikes,
        maturities=maturities,
        market_prices_eu=market_prices_eu,
        rates=rates,
        dividends=dividends,
        is_call=is_call,
        bid_ask_spreads=spreads,
        market_ivs_eu=iv_eu,
        provider_ivs=prov_ivs,
        n_quad=n_quad,
    )

    param_names = ["kappa", "theta_param", "sigma_v", "rho", "v0"]
    rows = []

    for obj_name in ACTIVE_OBJECTIVES:
        adapter = _FastLMAdapter(ev, obj_name)
        t0 = time.time()
        try:
            lm_res = levenberg_marquardt(
                objective=adapter,
                theta_init=DEFAULT_INITIAL_GUESS.copy(),
                lower_bounds=DEFAULT_LOWER_BOUNDS,
                upper_bounds=DEFAULT_UPPER_BOUNDS,
                max_iter=max_iter,
            )
            elapsed = time.time() - t0
            th = lm_res.optimal_theta
            feller_ok, feller_ratio = check_feller_condition(th[0], th[1], th[2])

            # Jacobian & Gauss-Newton Hessian conditioning (unscaled)
            J = lm_res.jacobian
            try:
                sv = np.linalg.svd(J, compute_uv=False)
                cond_J = float(sv[0] / sv[-1]) if sv[-1] > 1e-15 else np.inf
                cond_JtJ = float(cond_J ** 2) if np.isfinite(cond_J) else np.inf
                num_rank = int(np.sum(sv > 1e-10 * sv[0])) if sv[0] > 0 else 0
            except Exception:
                sv = np.full(5, np.nan)
                cond_J, cond_JtJ, num_rank = np.inf, np.inf, 0

            # Parameter-unit scaled Jacobian: J_scaled = J * diag(scale)
            scale = np.maximum(np.abs(th), 1e-4)
            J_scaled = J * scale[None, :]
            try:
                sv_s = np.linalg.svd(J_scaled, compute_uv=False)
                cond_J_s = float(sv_s[0] / sv_s[-1]) if sv_s[-1] > 1e-15 else np.inf
                cond_JtJ_s = float(cond_J_s ** 2) if np.isfinite(cond_J_s) else np.inf
            except Exception:
                cond_J_s, cond_JtJ_s = np.inf, np.inf

            # Boundary hits
            hit_lo = np.isclose(th, DEFAULT_LOWER_BOUNDS, atol=1e-6)
            hit_hi = np.isclose(th, DEFAULT_UPPER_BOUNDS, atol=1e-6)
            n_hits = int(hit_lo.sum() + hit_hi.sum())

            # Common pricing evaluation metrics (consistent European basis)
            metrics = ev.evaluate_common_metrics(th, bid_eu=bid_eu, ask_eu=ask_eu)

            row = {
                "date": date_str,
                "year": int(date_str[:4]),
                "regime": regime,
                "vix_close": float(vix_close),
                "S0": S0,
                "n_options": ev.N,
                "n_maturities": n_maturities,
                "objective": obj_name,
                "kappa": float(th[0]),
                "theta_param": float(th[1]),
                "sigma_v": float(th[2]),
                "rho": float(th[3]),
                "v0": float(th[4]),
                "converged": bool(lm_res.converged),
                "termination_reason": str(lm_res.message),
                "iterations": int(lm_res.iterations),
                "elapsed_sec": float(elapsed),
                "loss": float(lm_res.loss),
                "gradient_norm": float(lm_res.gradient_norm),
                "sv_1": float(sv[0]),
                "sv_2": float(sv[1]),
                "sv_3": float(sv[2]),
                "sv_4": float(sv[3]),
                "sv_5": float(sv[4]),
                "numerical_rank": num_rank,
                "cond_J": cond_J,
                "cond_JtJ": cond_JtJ,
                "cond_J_scaled": cond_J_s,
                "cond_JtJ_scaled": cond_JtJ_s,
                "feller_satisfied": bool(feller_ok),
                "feller_ratio": float(feller_ratio),
                "n_boundary_hits": n_hits,
            }
            for i_p, pname in enumerate(param_names):
                row[f"hit_lower_{pname}"] = bool(hit_lo[i_p])
                row[f"hit_upper_{pname}"] = bool(hit_hi[i_p])
            for mk, mv in metrics.items():
                row[f"is_{mk}" if not mk.startswith("n_eval") else f"is_{mk}"] = mv
            rows.append(row)

        except Exception as e:
            elapsed = time.time() - t0
            rows.append({
                "date": date_str,
                "year": int(date_str[:4]),
                "regime": regime,
                "vix_close": float(vix_close),
                "S0": S0,
                "n_options": ev.N,
                "n_maturities": n_maturities,
                "objective": obj_name,
                "kappa": np.nan, "theta_param": np.nan, "sigma_v": np.nan, "rho": np.nan, "v0": np.nan,
                "converged": False,
                "termination_reason": f"Exception: {e}",
                "iterations": 0,
                "elapsed_sec": float(elapsed),
                "loss": np.nan,
                "gradient_norm": np.nan,
            })

    return rows


def run_full_calibration(workers: int = 10, max_iter: int = 100, n_quad: int = 64):
    t_master = time.time()

    # Build clean 10-regime empirical classification panel (including 2025-12-31)
    spy_path = os.path.join(EXT_DIR, "spy_daily.parquet")
    vix_path = os.path.join(EXT_DIR, "vix_daily.parquet")
    reg_panel = build_10regime_panel(spy_path, vix_path)
    reg_panel_path = os.path.join(OUT_EMP, "regime_classification_panel_full.parquet")
    reg_panel.to_parquet(reg_panel_path, index=False)

    date_to_regime = dict(zip(reg_panel["date"], reg_panel["regime"]))
    date_to_vix = dict(zip(reg_panel["date"], reg_panel["vix_close"]))

    print("=" * 75)
    print(f"FULL 12-YEAR HESTON EMPIRICAL CALIBRATION (2014-2025)")
    print(f"  Objectives: {ACTIVE_OBJECTIVES} (common cold-start init)")
    print(f"  Workers: {workers}, max_iter: {max_iter}, n_quad: {n_quad}")
    print("=" * 75, flush=True)

    yearly_frames = []
    for year in range(2014, 2026):
        ckpt_path = os.path.join(CKPT_DIR, f"calib_{year}.parquet")
        proc_path = os.path.join(CACHE_DIR, f"processed_{year}.parquet")
        if not os.path.exists(proc_path):
            print(f"[{year}] WARNING: Missing processed file {proc_path}", flush=True)
            continue

        if os.path.exists(ckpt_path):
            df_yr_res = pd.read_parquet(ckpt_path)
            yearly_frames.append(df_yr_res)
            print(f"[{year}] Loaded from checkpoint: {len(df_yr_res)} rows ({df_yr_res['date'].nunique()} days)", flush=True)
            continue

        t_yr = time.time()
        df_proc = pd.read_parquet(proc_path)

        tasks = []
        for d_str, grp in df_proc.groupby("quote_date", sort=True):
            day_dict = {
                "spot": grp["spot"].to_numpy(dtype=np.float64),
                "strike": grp["strike"].to_numpy(dtype=np.float64),
                "tau": grp["tau"].to_numpy(dtype=np.float64),
                "mid_european": grp["mid_european"].to_numpy(dtype=np.float64),
                "bid_european": grp["bid_european"].to_numpy(dtype=np.float64),
                "ask_european": grp["ask_european"].to_numpy(dtype=np.float64),
                "rate": grp["rate"].to_numpy(dtype=np.float64),
                "div_yield": grp["div_yield"].to_numpy(dtype=np.float64),
                "is_call": (grp["option_type"] == "C").to_numpy(),
                "spread": grp["spread"].to_numpy(dtype=np.float64),
                "iv_european": grp["iv_european"].to_numpy(dtype=np.float64),
                "implied_volatility": grp["implied_volatility"].to_numpy(dtype=np.float64),
                "n_maturities": int(grp["expire_date"].nunique()),
            }
            reg = date_to_regime.get(d_str, "Unknown")
            vix = date_to_vix.get(d_str, np.nan)
            tasks.append((d_str, day_dict, reg, vix, n_quad, max_iter))

        yr_rows = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res_list in ex.map(_calibrate_day_worker, tasks, chunksize=5):
                    yr_rows.extend(res_list)
        else:
            for t in tasks:
                yr_rows.extend(_calibrate_day_worker(t))

        df_yr_res = pd.DataFrame(yr_rows)
        df_yr_res.to_parquet(ckpt_path, index=False)
        yearly_frames.append(df_yr_res)

        conv_summary = df_yr_res.groupby("objective")["converged"].mean().mul(100).round(1).to_dict()
        print(f"[{year}] Calibrated {len(tasks)} days ({len(df_yr_res)} runs) in {time.time()-t_yr:.1f}s | Conv%: {conv_summary}", flush=True)

    full_df = pd.concat(yearly_frames, ignore_index=True).sort_values(["date", "objective"]).reset_index(drop=True)
    pq_out = os.path.join(OUT_EMP, "empirical_calibration_panel_full.parquet")
    csv_out = os.path.join(OUT_EMP, "empirical_calibration_panel_full.csv")
    full_df.to_parquet(pq_out, index=False)
    full_df.to_csv(csv_out, index=False)

    # Save calibration diagnostics table (aggregated by objective)
    diag_rows = []
    for obj, grp in full_df.groupby("objective"):
        diag_rows.append({
            "objective": obj,
            "n_attempts": len(grp),
            "n_converged": int(grp["converged"].sum()),
            "convergence_rate_pct": float(grp["converged"].mean() * 100.0),
            "mean_iterations": float(grp["iterations"].mean()),
            "median_iterations": float(grp["iterations"].median()),
            "mean_time_sec": float(grp["elapsed_sec"].mean()),
            "total_time_sec": float(grp["elapsed_sec"].sum()),
            "mean_boundary_hits": float(grp["n_boundary_hits"].mean()),
            "pct_any_boundary_hit": float((grp["n_boundary_hits"] > 0).mean() * 100.0),
            "feller_satisfaction_pct": float(grp["feller_satisfied"].mean() * 100.0),
            "feller_violation_pct": float((~grp["feller_satisfied"]).mean() * 100.0),
            "mean_feller_ratio": float(grp["feller_ratio"].mean()),
            "median_feller_ratio": float(grp["feller_ratio"].median()),
            "median_cond_J": float(grp["cond_J"].replace([np.inf, -np.inf], np.nan).median()),
            "median_cond_JtJ": float(grp["cond_JtJ"].replace([np.inf, -np.inf], np.nan).median()),
            "median_cond_J_scaled": float(grp["cond_J_scaled"].replace([np.inf, -np.inf], np.nan).median()),
            "median_cond_JtJ_scaled": float(grp["cond_JtJ_scaled"].replace([np.inf, -np.inf], np.nan).median()),
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(os.path.join(OUT_BASE, "calibration_diagnostics.csv"), index=False)

    print("\n" + "=" * 75)
    print(f"FULL EMPIRICAL CALIBRATION COMPLETE in {time.time()-t_master:.1f}s")
    print(f"  Total days: {full_df['date'].nunique()}, Total rows: {len(full_df)}")
    print(diag_df[["objective", "n_attempts", "convergence_rate_pct", "mean_iterations", "feller_violation_pct", "median_cond_JtJ"]].to_string(index=False))
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--n-quad", type=int, default=64)
    args = parser.parse_args()
    run_full_calibration(workers=args.workers, max_iter=args.max_iter, n_quad=args.n_quad)
