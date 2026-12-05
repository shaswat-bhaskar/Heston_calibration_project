"""
Daily Panel Heston Calibration Runner.

Orchestrates the single-pass calibration pipeline:
  1. Load daily option data from JSON via FastSPYOptionLoader
  2. Apply 11-step BCC97 filter pipeline
  3. De-Americanize via CRR binomial trees
  4. Calibrate under all four distinct objective functions (L1, L2, L3, L5)
  5. Record parameters, losses, and Jacobian diagnostics
  6. Save daily results to disk
"""

import os
import sys
import time
import argparse
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd

from src.utils.constants import (
    DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS,
    HestonParams, check_feller_condition,
)
from src.preprocessing.fast_loader import FastSPYOptionLoader
from src.preprocessing.filters import apply_filter_pipeline, FilterConfig
from src.preprocessing.deamericanize import deamericanize_daily_vectorized
from src.calibration.objectives import MultiObjectiveCalibration, ObjectiveType
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.analysis.statistics import jacobian_condition_number


# =========================================================================
# Objective function registry
# =========================================================================

OBJECTIVE_REGISTRY = {
    "L1_dollar": ObjectiveType.DOLLAR_SSE,
    "L2_relative": ObjectiveType.RELATIVE_SSE,
    "L3_vega": ObjectiveType.VEGA_WEIGHTED,
    "L5_spread": ObjectiveType.SPREAD_WEIGHTED,
}

ACTIVE_OBJECTIVES = [
    "L1_dollar",
    "L2_relative",
    "L3_vega",
    "L5_spread",
]


class _LMAdapter:
    """Adapts MultiObjectiveCalibration for the Levenberg-Marquardt interface."""

    def __init__(self, multi_obj: MultiObjectiveCalibration, obj_type: ObjectiveType):
        self._multi_obj = multi_obj
        self._obj_type = obj_type
        self.N = multi_obj.N

    def evaluate(self, theta: np.ndarray):
        return self._multi_obj.evaluate(theta, self._obj_type)


# =========================================================================
# Single-day calibration
# =========================================================================

def calibrate_single_day(
    df_day: pd.DataFrame,
    theta_warmstart: np.ndarray,
    objectives: List[str] = None,
    n_quad: int = 64,
    max_iter: int = 50,
    price_col: str = "mid_european",
) -> Dict[str, Any]:
    """
    Calibrate Heston model to a single daily option cross-section
    under one or more objective functions.

    Args:
        df_day: filtered + de-Americanized daily DataFrame
        theta_warmstart: initial parameter guess (5-element array)
        objectives: list of objective names (default: ACTIVE_OBJECTIVES, the 4 retained objectives)
        n_quad: number of quadrature nodes
        max_iter: max LM iterations per objective
        price_col: column containing target prices

    Returns:
        dict with results per objective, plus shared metadata
    """
    if objectives is None:
        objectives = list(ACTIVE_OBJECTIVES)

    S0 = float(df_day["spot"].iloc[0])
    date_str = str(df_day["quote_date"].iloc[0])
    
    strikes = df_day["strike"].values.astype(np.float64)
    maturities = df_day["tau"].values.astype(np.float64)
    market_prices = df_day[price_col].values.astype(np.float64)
    rates = df_day["rate"].values.astype(np.float64)
    dividends = df_day["div_yield"].values.astype(np.float64)
    is_call = (df_day["option_type"] == "C").values
    
    # Market IVs and spreads for objectives that need them
    market_ivs = None
    if "implied_volatility" in df_day.columns:
        iv_vals = df_day["implied_volatility"].values.astype(np.float64)
        if np.all(np.isfinite(iv_vals)) and np.all(iv_vals > 0):
            market_ivs = iv_vals
    
    bid_ask_spreads = None
    if "spread" in df_day.columns:
        sp_vals = df_day["spread"].values.astype(np.float64)
        if np.all(np.isfinite(sp_vals)):
            bid_ask_spreads = sp_vals
    
    # Construct the multi-objective calibration object
    multi_obj = MultiObjectiveCalibration(
        S0=S0,
        strikes=strikes,
        maturities=maturities,
        market_prices=market_prices,
        rates=rates,
        dividends=dividends,
        is_call=is_call,
        market_ivs=market_ivs,
        bid_ask_spreads=bid_ask_spreads,
        n_quad=n_quad,
    )
    
    results = {
        "date": date_str,
        "S0": S0,
        "n_options": len(strikes),
        "n_maturities": len(np.unique(maturities)),
        "objectives": {},
    }
    
    for obj_name in objectives:
        if obj_name not in OBJECTIVE_REGISTRY:
            print(f"  WARNING: Unknown objective '{obj_name}', skipping.")
            continue
        
        obj_type = OBJECTIVE_REGISTRY[obj_name]
        t0 = time.time()
        adapter = _LMAdapter(multi_obj, obj_type)
        
        try:
            lm_result = levenberg_marquardt(
                objective=adapter,
                theta_init=theta_warmstart.copy(),
                lower_bounds=DEFAULT_LOWER_BOUNDS,
                upper_bounds=DEFAULT_UPPER_BOUNDS,
                max_iter=max_iter,
            )
            
            elapsed = time.time() - t0
            theta_opt = lm_result.optimal_theta
            feller_ok, feller_ratio = check_feller_condition(
                theta_opt[0], theta_opt[1], theta_opt[2]
            )
            
            # Jacobian conditioning at solution
            cond_num = jacobian_condition_number(lm_result.jacobian)
            
            results["objectives"][obj_name] = {
                "theta": theta_opt.tolist(),
                "kappa": float(theta_opt[0]),
                "theta_param": float(theta_opt[1]),
                "sigma_v": float(theta_opt[2]),
                "rho": float(theta_opt[3]),
                "v0": float(theta_opt[4]),
                "loss": float(lm_result.loss),
                "iterations": lm_result.iterations,
                "converged": lm_result.converged,
                "gradient_norm": float(lm_result.gradient_norm),
                "condition_number": float(cond_num),
                "feller_satisfied": feller_ok,
                "feller_ratio": float(feller_ratio),
                "elapsed_sec": elapsed,
                "message": lm_result.message,
            }
        except Exception as e:
            elapsed = time.time() - t0
            results["objectives"][obj_name] = {
                "theta": [np.nan] * 5,
                "loss": np.nan,
                "converged": False,
                "error": str(e),
                "elapsed_sec": elapsed,
            }
    
    return results


# =========================================================================
# Panel runner
# =========================================================================

def run_panel_calibration(
    json_dir: str,
    external_dir: str,
    output_dir: str,
    years: List[int],
    objectives: List[str] = None,
    max_days_per_year: Optional[int] = None,
    n_quad: int = 64,
    max_iter: int = 50,
    filter_config: Optional[FilterConfig] = None,
    n_crr_steps: int = 200,
    warm_start: bool = True,
) -> pd.DataFrame:
    """
    Run full panel calibration across multiple years.

    Args:
        json_dir: directory containing annual SPY JSON files
        external_dir: directory containing external Parquet files
        output_dir: directory to save results
        years: list of years to process
        objectives: list of objective names (default: ACTIVE_OBJECTIVES, 4 retained objectives)
        max_days_per_year: limit days per year (for pilot runs)
        n_quad: quadrature nodes
        max_iter: max LM iterations
        filter_config: preprocessing filter configuration
        n_crr_steps: CRR tree steps for de-Americanization
        warm_start: use previous day's parameters as initial guess

    Returns:
        DataFrame with all calibration results
    """
    if objectives is None:
        objectives = list(ACTIVE_OBJECTIVES)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize loader
    loader = FastSPYOptionLoader(
        json_dir=json_dir,
        external_dir=external_dir,
    )
    
    if filter_config is None:
        filter_config = FilterConfig()
    
    all_results = []
    all_filter_results = []
    theta_prev = DEFAULT_INITIAL_GUESS.copy()
    
    n_processed = 0
    n_skipped = 0
    t_start = time.time()
    
    print("=" * 70)
    print("HESTON PANEL CALIBRATION — MULTI-OBJECTIVE")
    print(f"  Years: {years}")
    print(f"  Objectives: {objectives}")
    print(f"  Quadrature nodes: {n_quad}")
    print(f"  Max LM iterations: {max_iter}")
    print(f"  CRR steps: {n_crr_steps}")
    print(f"  Warm start: {warm_start}")
    print("=" * 70)
    
    for year in years:
        daily_dfs = loader.load_year_days(year, max_days=max_days_per_year)
        for date_str in sorted(daily_dfs.keys()):
            df_raw = daily_dfs[date_str]
            # --- Step 1: Filter ---
        df_filtered, filt_result = apply_filter_pipeline(df_raw, config=filter_config)
        all_filter_results.append(filt_result)
        
        if not filt_result.surface_adequate:
            n_skipped += 1
            continue
        
        # --- Step 2: De-Americanize ---
        try:
            df_deam = deamericanize_daily_vectorized(
                df_filtered, n_steps=n_crr_steps
            )
        except Exception as e:
            print(f"  [{date_str}] De-Americanization failed: {e}")
            n_skipped += 1
            continue
        
        # Require mid_european column
        if "mid_european" not in df_deam.columns or df_deam["mid_european"].isna().all():
            n_skipped += 1
            continue
        
        # Drop rows with invalid European prices
        df_clean = df_deam[
            df_deam["mid_european"].notna() & (df_deam["mid_european"] > 0)
        ].copy()
        
        if len(df_clean) < filter_config.min_total_contracts:
            n_skipped += 1
            continue
        
        # --- Step 3: Calibrate under all objectives ---
        theta_init = theta_prev.copy() if warm_start else DEFAULT_INITIAL_GUESS.copy()
        
        day_results = calibrate_single_day(
            df_clean,
            theta_warmstart=theta_init,
            objectives=objectives,
            n_quad=n_quad,
            max_iter=max_iter,
            price_col="mid_european",
        )
        
        # --- Step 4: Record results ---
        for obj_name, obj_result in day_results["objectives"].items():
            row = {
                "date": date_str,
                "objective": obj_name,
                "S0": day_results["S0"],
                "n_options": day_results["n_options"],
                "n_maturities": day_results["n_maturities"],
            }
            row.update(obj_result)
            all_results.append(row)
        
        # Warm start: use L1 (dollar) parameters as next day's initial guess
        if warm_start and "L1_dollar" in day_results["objectives"]:
            l1_result = day_results["objectives"]["L1_dollar"]
            if l1_result.get("converged", False):
                theta_prev = np.array(l1_result["theta"])
        
        n_processed += 1
        
        # Progress logging
        if n_processed % 50 == 0:
            elapsed = time.time() - t_start
            rate = n_processed / max(elapsed, 1)
            print(f"  Processed {n_processed} days ({n_skipped} skipped), "
                  f"{rate:.1f} days/sec, elapsed {elapsed:.0f}s")
        elif n_processed <= 5:
            # Detailed logging for first few days
            for obj_name, obj_result in day_results["objectives"].items():
                conv = "OK" if obj_result.get("converged", False) else "NO"
                loss = obj_result.get("loss", float("nan"))
                t_sec = obj_result.get("elapsed_sec", 0)
                print(f"  [{date_str}] {obj_name}: loss={loss:.6f}, "
                      f"conv={conv}, {t_sec:.2f}s")
    
    # --- Final output ---
    panel = pd.DataFrame(all_results)
    
    elapsed_total = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"CALIBRATION COMPLETE")
    print(f"  Days processed: {n_processed}")
    print(f"  Days skipped (inadequate surface): {n_skipped}")
    print(f"  Total results: {len(panel)} rows")
    print(f"  Total time: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")
    print("=" * 70)
    
    # Save results
    if not panel.empty:
        panel_path = os.path.join(output_dir, "calibration_panel.parquet")
        panel.to_parquet(panel_path, index=False)
        print(f"  Saved panel to: {panel_path}")
        
        # Also save as CSV for easy inspection
        csv_path = os.path.join(output_dir, "calibration_panel.csv")
        panel.to_csv(csv_path, index=False)
        print(f"  Saved CSV to: {csv_path}")
    
    # Save filter attrition
    if all_filter_results:
        from src.preprocessing.filters import build_attrition_table
        attrition = build_attrition_table(all_filter_results)
        attrition_path = os.path.join(output_dir, "attrition_table.csv")
        attrition.to_csv(attrition_path, index=False)
        print(f"  Saved attrition table to: {attrition_path}")
    
    return panel


# =========================================================================
# CLI entry point
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run Heston multi-objective panel calibration on SPY options."
    )
    parser.add_argument(
        "--json-dir", type=str, required=True,
        help="Directory containing annual SPY JSON files (spy_options_data_XX.json)"
    )
    parser.add_argument(
        "--external-dir", type=str, required=True,
        help="Directory containing external Parquet files (spy_daily, vix, treasury, div)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="results/calibration",
        help="Output directory for results"
    )
    parser.add_argument(
        "--years", type=int, nargs="+", default=list(range(2014, 2026)),
        help="Years to process"
    )
    parser.add_argument(
        "--objectives", type=str, nargs="+", default=None,
        help="Objective names (default: all four). Choices: "
             + ", ".join(OBJECTIVE_REGISTRY.keys())
    )
    parser.add_argument(
        "--max-days", type=int, default=None,
        help="Max days per year (for pilot runs)"
    )
    parser.add_argument(
        "--n-quad", type=int, default=64,
        help="Number of Gauss-Legendre quadrature nodes"
    )
    parser.add_argument(
        "--max-iter", type=int, default=50,
        help="Max LM iterations per objective"
    )
    parser.add_argument(
        "--crr-steps", type=int, default=200,
        help="CRR tree steps for de-Americanization"
    )
    parser.add_argument(
        "--no-warm-start", action="store_true",
        help="Disable warm-starting from previous day's parameters"
    )
    
    args = parser.parse_args()
    
    # Configure stdout for UTF-8
    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    
    panel = run_panel_calibration(
        json_dir=args.json_dir,
        external_dir=args.external_dir,
        output_dir=args.output_dir,
        years=args.years,
        objectives=args.objectives,
        max_days_per_year=args.max_days,
        n_quad=args.n_quad,
        max_iter=args.max_iter,
        n_crr_steps=args.crr_steps,
        warm_start=not args.no_warm_start,
    )
    
    return panel


if __name__ == "__main__":
    main()
