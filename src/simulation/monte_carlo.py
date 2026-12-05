"""
Monte Carlo Simulation Engine for Heston Calibration Objectives.

Runs R replications of:
  1. Generate true Heston prices on a fixed (K, T) grid
  2. Add controlled market noise to create observed prices
  3. Calibrate under all four objectives (L1, L2, L3, L5)
  4. Record parameter estimates, losses, and convergence diagnostics

Only the calibration objective varies across runs on each replication;
observed prices, initial guess, bounds, optimizer tolerances, and grid are identical.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

from src.calibration.objectives import MultiObjectiveCalibration, ObjectiveType, _bs_vega
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.utils.constants import (
    DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS,
    check_feller_condition,
)
from src.simulation.synthetic_surface import build_synthetic_surface
from src.simulation.noise import (
    add_gaussian_price_noise, add_synthetic_spreads, compute_obs_ivs,
)


OBJECTIVE_MAP = {
    "L1_dollar":   ObjectiveType.DOLLAR_SSE,
    "L2_relative": ObjectiveType.RELATIVE_SSE,
    "L3_vega":     ObjectiveType.VEGA_WEIGHTED,
    "L5_spread":   ObjectiveType.SPREAD_WEIGHTED,
}


class _LMAdapter:
    """Adapts MultiObjectiveCalibration for the LM solver interface."""
    def __init__(self, multi_obj, obj_type):
        self._multi_obj = multi_obj
        self._obj_type = obj_type
        self.N = multi_obj.N
    
    def evaluate(self, theta):
        return self._multi_obj.evaluate(theta, self._obj_type)


def calibrate_one_surface(
    surface: Dict[str, Any],
    objectives: List[str] = None,
    theta_init: np.ndarray = None,
    max_iter: int = 200,
    n_quad: int = 64,
) -> Dict[str, Dict[str, Any]]:
    """
    Calibrate all objectives on one (possibly noisy) synthetic surface.
    
    Args:
        surface: dict from build_synthetic_surface + noise
        objectives: list of objective names (default: all 4 active objectives)
        theta_init: starting point (default: DEFAULT_INITIAL_GUESS)
        max_iter: max LM iterations
        n_quad: quadrature nodes
        
    Returns:
        dict mapping objective name -> result dict
    """
    if objectives is None:
        objectives = list(OBJECTIVE_MAP.keys())
    if theta_init is None:
        theta_init = DEFAULT_INITIAL_GUESS.copy()
    
    # Use observed (noisy) prices if available, else true prices
    market_prices = surface.get("obs_prices", surface["true_prices"])
    market_ivs = surface.get("obs_ivs", surface.get("true_ivs"))
    bid_ask_spreads = surface.get("spread")
    
    # Build the multi-objective calibration object
    multi_obj = MultiObjectiveCalibration(
        S0=surface["S0"],
        strikes=surface["strikes"],
        maturities=surface["maturities"],
        market_prices=market_prices,
        rates=surface["rates"],
        dividends=surface["dividends"],
        is_call=surface["is_call"],
        market_ivs=market_ivs,
        bid_ask_spreads=bid_ask_spreads,
        n_quad=n_quad,
    )
    
    true_params = surface["true_params"]
    results = {}
    
    for obj_name in objectives:
        obj_type = OBJECTIVE_MAP[obj_name]
        adapter = _LMAdapter(multi_obj, obj_type)
        
        t0 = time.time()
        try:
            lm_res = levenberg_marquardt(
                objective=adapter,
                theta_init=theta_init.copy(),
                lower_bounds=DEFAULT_LOWER_BOUNDS,
                upper_bounds=DEFAULT_UPPER_BOUNDS,
                max_iter=max_iter,
            )
            elapsed = time.time() - t0
            
            theta_hat = lm_res.optimal_theta
            errors = theta_hat - true_params
            abs_errors = np.abs(errors)
            
            # Check boundary hits
            at_lower = np.isclose(theta_hat, DEFAULT_LOWER_BOUNDS, atol=1e-6)
            at_upper = np.isclose(theta_hat, DEFAULT_UPPER_BOUNDS, atol=1e-6)
            n_boundary_hits = int(at_lower.sum() + at_upper.sum())
            
            # Feller condition
            feller_ok, feller_ratio = check_feller_condition(
                theta_hat[0], theta_hat[1], theta_hat[2]
            )
            
            # Pricing RMSE and MAE at the solution
            model_p, _ = multi_obj._compute_model_prices_and_jacobian(theta_hat)
            price_errors = model_p - market_prices
            pricing_rmse = float(np.sqrt(np.mean(price_errors**2)))
            pricing_mae = float(np.mean(np.abs(price_errors)))
            
            results[obj_name] = {
                "converged": lm_res.converged,
                "iterations": lm_res.iterations,
                "final_loss": float(lm_res.loss),
                "gradient_norm": float(lm_res.gradient_norm),
                "message": lm_res.message,
                "elapsed_sec": elapsed,
                # True parameters
                "true_kappa": float(true_params[0]),
                "true_theta": float(true_params[1]),
                "true_sigma_v": float(true_params[2]),
                "true_rho": float(true_params[3]),
                "true_v0": float(true_params[4]),
                # Estimated parameters
                "est_kappa": float(theta_hat[0]),
                "est_theta": float(theta_hat[1]),
                "est_sigma_v": float(theta_hat[2]),
                "est_rho": float(theta_hat[3]),
                "est_v0": float(theta_hat[4]),
                # Errors
                "error_kappa": float(errors[0]),
                "error_theta": float(errors[1]),
                "error_sigma_v": float(errors[2]),
                "error_rho": float(errors[3]),
                "error_v0": float(errors[4]),
                # Absolute errors
                "abs_error_kappa": float(abs_errors[0]),
                "abs_error_theta": float(abs_errors[1]),
                "abs_error_sigma_v": float(abs_errors[2]),
                "abs_error_rho": float(abs_errors[3]),
                "abs_error_v0": float(abs_errors[4]),
                # Diagnostics
                "pricing_rmse": pricing_rmse,
                "pricing_mae": pricing_mae,
                "n_boundary_hits": n_boundary_hits,
                "feller_satisfied": feller_ok,
                "feller_ratio": float(feller_ratio),
                "error": None,
            }
            
        except Exception as e:
            elapsed = time.time() - t0
            results[obj_name] = {
                "converged": False,
                "iterations": 0,
                "final_loss": np.nan,
                "elapsed_sec": elapsed,
                "error": str(e),
                # Fill NaN for all parameter fields
                **{f"true_{p}": float(true_params[i]) for i, p in enumerate(["kappa","theta","sigma_v","rho","v0"])},
                **{f"est_{p}": np.nan for p in ["kappa","theta","sigma_v","rho","v0"]},
                **{f"error_{p}": np.nan for p in ["kappa","theta","sigma_v","rho","v0"]},
                **{f"abs_error_{p}": np.nan for p in ["kappa","theta","sigma_v","rho","v0"]},
                "pricing_rmse": np.nan,
                "pricing_mae": np.nan,
                "n_boundary_hits": 0,
                "feller_satisfied": False,
                "feller_ratio": np.nan,
                "gradient_norm": np.nan,
                "message": f"Exception: {e}",
            }
    
    return results


def run_monte_carlo(
    R: int = 10,
    seed: int = 20260930,
    sigma_noise: float = 0.01,
    spread_fraction: float = 0.02,
    S0: float = 100.0,
    r: float = 0.02,
    q: float = 0.015,
    true_params: np.ndarray = None,
    moneyness_grid: np.ndarray = None,
    maturity_grid: np.ndarray = None,
    theta_init: np.ndarray = None,
    max_iter: int = 200,
    n_quad: int = 64,
    objectives: List[str] = None,
    include_clean_test: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the full Monte Carlo simulation.
    
    Args:
        R: number of noisy replications
        seed: random seed (stored in metadata for reproducibility)
        sigma_noise: additive Gaussian noise std dev
        spread_fraction: proportional spread for synthetic bid-ask
        S0, r, q: market parameters
        true_params: [kappa, theta, sigma_v, rho, v0]
        moneyness_grid: K/S0 values
        maturity_grid: maturities in years
        theta_init: starting point for LM
        max_iter: max LM iterations
        n_quad: quadrature nodes
        objectives: list of objective names
        include_clean_test: also run 1 replication with no noise
        verbose: print progress
        
    Returns:
        dict with:
          - "results_df": DataFrame (one row per replication x objective)
          - "clean_results_df": DataFrame for clean-data test
          - "surface_metadata": surface construction details
          - "simulation_metadata": seed, noise model, etc.
    """
    if true_params is None:
        true_params = np.array([2.50, 0.040, 0.45, -0.65, 0.035])
    if objectives is None:
        objectives = list(OBJECTIVE_MAP.keys())
    if theta_init is None:
        theta_init = DEFAULT_INITIAL_GUESS.copy()
    
    rng = np.random.default_rng(seed)
    
    # ---- Build the TRUE surface (shared across all replications) ----
    if verbose:
        print("Building true Heston surface...")
    surface_clean = build_synthetic_surface(
        S0=S0, r=r, q=q,
        true_params=true_params,
        moneyness_grid=moneyness_grid,
        maturity_grid=maturity_grid,
        n_quad=n_quad,
    )
    
    if verbose:
        print(f"  N={surface_clean['N']} contracts, "
              f"maturities={surface_clean['maturity_grid'].tolist()}, "
              f"moneyness={surface_clean['moneyness_grid'].tolist()}")
        print(f"  True prices: min={surface_clean['true_prices'].min():.4f}, "
              f"max={surface_clean['true_prices'].max():.4f}")
        print(f"  True IVs: min={surface_clean['true_ivs'].min():.4f}, "
              f"max={surface_clean['true_ivs'].max():.4f}")
        if surface_clean["iv_inversion_failed"]:
            print(f"  WARNING: {len(surface_clean['iv_inversion_failed'])} IV inversions failed on clean data")
    
    # ---- Clean-data test (no noise) ----
    clean_results = []
    if include_clean_test:
        if verbose:
            print("\n--- Clean-data test (no noise) ---")
        # Use true prices directly, with true IVs
        clean_surface = dict(surface_clean)
        clean_surface["obs_prices"] = surface_clean["true_prices"].copy()
        clean_surface["obs_ivs"] = surface_clean["true_ivs"].copy()
        # Need spreads for L5 even in clean test
        clean_surface = add_synthetic_spreads(clean_surface, spread_fraction=spread_fraction)
        
        res = calibrate_one_surface(
            clean_surface, objectives=objectives,
            theta_init=theta_init, max_iter=max_iter, n_quad=n_quad,
        )
        for obj_name, obj_res in res.items():
            row = {"replication_id": 0, "objective": obj_name, "noise_type": "clean"}
            row.update(obj_res)
            clean_results.append(row)
            if verbose:
                conv = "OK" if obj_res["converged"] else "NO"
                maxerr = max(obj_res.get(f"abs_error_{p}", 0) for p in ["kappa","theta","sigma_v","rho","v0"])
                print(f"  {obj_name}: conv={conv}, max_param_error={maxerr:.6f}, "
                      f"loss={obj_res['final_loss']:.2e}, iters={obj_res['iterations']}")
    
    # ---- Noisy replications ----
    all_results = []
    t0_total = time.time()
    
    if verbose:
        print(f"\n--- Noisy Monte Carlo: R={R}, sigma_noise={sigma_noise} ---")
    
    for rep in range(1, R + 1):
        # 1. Add noise (new draw each replication)
        noisy_surface = add_gaussian_price_noise(
            surface_clean, sigma_noise=sigma_noise, rng=rng,
        )
        # 2. Compute observed IVs from noisy prices
        noisy_surface = compute_obs_ivs(noisy_surface)
        # 3. Add synthetic spreads
        noisy_surface = add_synthetic_spreads(noisy_surface, spread_fraction=spread_fraction)
        
        # 4. Calibrate under all objectives
        rep_results = calibrate_one_surface(
            noisy_surface, objectives=objectives,
            theta_init=theta_init, max_iter=max_iter, n_quad=n_quad,
        )
        
        for obj_name, obj_res in rep_results.items():
            row = {
                "replication_id": rep,
                "objective": obj_name,
                "noise_type": f"gaussian_{sigma_noise}",
                "n_iv_failures": noisy_surface.get("n_iv_failures", 0),
                "n_floored": noisy_surface.get("n_floored", 0),
            }
            row.update(obj_res)
            all_results.append(row)
        
        if verbose:
            elapsed = time.time() - t0_total
            # Show convergence summary for this replication
            n_conv = sum(1 for o in objectives if rep_results[o]["converged"])
            print(f"  Rep {rep:3d}/{R}: {n_conv}/{len(objectives)} converged, "
                  f"elapsed={elapsed:.1f}s")
    
    total_time = time.time() - t0_total
    
    # ---- Build output ----
    results_df = pd.DataFrame(all_results)
    clean_df = pd.DataFrame(clean_results) if clean_results else pd.DataFrame()
    
    metadata = {
        "seed": seed,
        "R": R,
        "sigma_noise": sigma_noise,
        "spread_fraction": spread_fraction,
        "noise_model": f"Gaussian(0, {sigma_noise}^2), floor=0.001",
        "spread_model": f"proportional({spread_fraction}), min=0.01",
        "S0": S0,
        "r": r,
        "q": q,
        "true_params": true_params.tolist(),
        "param_ordering": ["kappa", "theta", "sigma_v", "rho", "v0"],
        "theta_init": theta_init.tolist(),
        "lower_bounds": DEFAULT_LOWER_BOUNDS.tolist(),
        "upper_bounds": DEFAULT_UPPER_BOUNDS.tolist(),
        "max_iter": max_iter,
        "n_quad": n_quad,
        "N_contracts": surface_clean["N"],
        "moneyness_grid": surface_clean["moneyness_grid"].tolist(),
        "maturity_grid": surface_clean["maturity_grid"].tolist(),
        "total_time_sec": total_time,
        "objectives": objectives,
    }
    
    if verbose:
        print(f"\n  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    
    return {
        "results_df": results_df,
        "clean_results_df": clean_df,
        "surface_clean": surface_clean,
        "simulation_metadata": metadata,
    }
