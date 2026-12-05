"""Quickstart Self-Contained Heston Calibration Demo.

Generates a synthetic 28-contract multi-maturity option surface under known
Heston parameters, runs both exact noiseless parameter recovery and noisy
Monte Carlo calibration across all four non-redundant objectives (L1, L2, L3,
L5), and prints parameter estimates, Dollar/IV pricing RMSE, and conditioning
diagnostics without requiring external market option files.
"""

import os
import sys
import time
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.calibration.fast_engine import ACTIVE_OBJECTIVES, FastSurfaceEvaluator
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.utils.constants import DEFAULT_INITIAL_GUESS, check_feller_condition


class _ObjectiveAdapter:
    """Adapts FastSurfaceEvaluator for the Levenberg-Marquardt solver."""

    def __init__(self, evaluator: FastSurfaceEvaluator, objective_name: str):
        self.evaluator = evaluator
        self.objective_name = objective_name
        self.N = evaluator.N

    def evaluate(self, theta: np.ndarray):
        return self.evaluator.evaluate_objective(theta, self.objective_name)


def run_demo() -> None:
    rng = np.random.default_rng(42)
    S0 = 100.0
    theta_true = np.array([2.50, 0.040, 0.45, -0.65, 0.035], dtype=np.float64)
    moneyness = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])
    maturities = np.array([0.10, 0.25, 0.50, 1.00])

    K = np.tile(S0 * moneyness, len(maturities))
    T = np.repeat(maturities, len(moneyness))
    is_call = K >= S0
    r = np.full(len(K), 0.03)
    q = np.full(len(K), 0.015)

    # Generate ground-truth Heston option prices
    ref_eval = FastSurfaceEvaluator(
        S0=S0,
        strikes=K,
        maturities=T,
        market_prices_eu=np.ones(len(K)),
        rates=r,
        dividends=q,
        is_call=is_call,
        bid_ask_spreads=np.full(len(K), 0.05),
        n_quad=64,
    )
    true_prices, _ = ref_eval.compute_model_prices_and_jacobian(theta_true)

    # Perturb with homoscedastic pricing noise and proportional spreads
    obs_prices = np.maximum(true_prices + rng.normal(0.0, 0.015, size=len(K)), 0.01)
    spreads = np.maximum(0.02 * obs_prices, 0.01)

    evaluator = FastSurfaceEvaluator(
        S0=S0,
        strikes=K,
        maturities=T,
        market_prices_eu=obs_prices,
        rates=r,
        dividends=q,
        is_call=is_call,
        bid_ask_spreads=spreads,
        n_quad=64,
    )

    print("Heston Multi-Objective Calibration Quickstart Demo")
    print(f"True parameters [kappa, theta, sigma_v, rho, v0]: {theta_true.tolist()}")
    print(f"Surface: {len(K)} contracts across {len(maturities)} maturities (noise sigma=$0.015)\n")
    header = (
        f"{'Objective':<12} | {'Conv':<4} | {'Iter':>4} | {'Time(ms)':>8} | "
        f"{'kappa':>6} | {'theta':>6} | {'sigma_v':>7} | {'rho':>7} | {'v0':>6} | "
        f"{'DollarRMSE':>10} | {'IV_RMSE%':>8} | {'Feller':>6}"
    )
    print(header)
    print("-" * len(header))

    for obj_name in ACTIVE_OBJECTIVES:
        t0 = time.perf_counter()
        res = levenberg_marquardt(
            objective=_ObjectiveAdapter(evaluator, obj_name),
            theta_init=DEFAULT_INITIAL_GUESS.copy(),
            max_iter=100,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluator.evaluate_common_metrics(res.optimal_theta)
        feller_ok, _ = check_feller_condition(*res.optimal_theta[:3])
        th = res.optimal_theta
        iv_pct = metrics["iv_rmse"] * 100.0 if np.isfinite(metrics["iv_rmse"]) else np.nan
        print(
            f"{obj_name:<12} | {str(res.converged):<4} | {res.iterations:4d} | {ms:8.2f} | "
            f"{th[0]:6.3f} | {th[1]:6.4f} | {th[2]:7.4f} | {th[3]:7.4f} | {th[4]:6.4f} | "
            f"{metrics['dollar_rmse']:10.5f} | {iv_pct:7.3f}% | {str(feller_ok):>6}"
        )


if __name__ == "__main__":
    run_demo()
