"""Integration tests for multi-objective calibration, Monte Carlo smoke runs, and statistics."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.analysis.regime_classifier_10 import build_10regime_panel, sample_stratified_dates
from src.analysis.statistics import (
    diebold_mariano_test,
    feller_condition_stats,
    identifiability_analysis,
    jacobian_condition_number,
    parameter_dispersion,
)
from src.calibration.fast_engine import ACTIVE_OBJECTIVES, FastSurfaceEvaluator
from src.calibration.levenberg_marquardt import levenberg_marquardt
from src.calibration.objectives import MultiObjectiveCalibration, ObjectiveType
from src.calibration.runner import OBJECTIVE_REGISTRY
from src.simulation.monte_carlo import OBJECTIVE_MAP, run_monte_carlo
from src.simulation.regime_configs import SYNTHETIC_REGIMES
from src.utils.constants import DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS


class _FastAdapter:
    def __init__(self, evaluator: FastSurfaceEvaluator, obj_name: str):
        self.ev = evaluator
        self.obj_name = obj_name
        self.N = evaluator.N

    def evaluate(self, theta: np.ndarray):
        return self.ev.evaluate_objective(theta, self.obj_name)


class _RefAdapter:
    def __init__(self, multi_obj: MultiObjectiveCalibration, obj_type: ObjectiveType):
        self.multi_obj = multi_obj
        self.obj_type = obj_type
        self.N = multi_obj.N

    def evaluate(self, theta: np.ndarray):
        return self.multi_obj.evaluate(theta, self.obj_type)


def test_active_objectives_exclude_duplicate_l4() -> None:
    expected = {"L1_dollar", "L2_relative", "L3_vega", "L5_spread"}
    assert set(ACTIVE_OBJECTIVES) == expected
    assert set(OBJECTIVE_REGISTRY.keys()) == expected
    assert set(OBJECTIVE_MAP.keys()) == expected
    assert {ot.value for ot in ObjectiveType} == expected


def test_noiseless_recovery_all_four_objectives() -> None:
    theta_true = np.array([2.2, 0.045, 0.42, -0.68, 0.038], dtype=np.float64)
    K = np.tile(np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]), 3)
    T = np.repeat(np.array([0.10, 0.25, 0.75]), 7)
    is_call = K >= 100.0
    r = np.full(len(K), 0.03)
    q = np.full(len(K), 0.015)

    ref_ev = FastSurfaceEvaluator(
        S0=100.0,
        strikes=K,
        maturities=T,
        market_prices_eu=np.ones(len(K)),
        rates=r,
        dividends=q,
        is_call=is_call,
        bid_ask_spreads=np.full(len(K), 0.05),
    )
    true_prices, _ = ref_ev.compute_model_prices_and_jacobian(theta_true)
    ev = FastSurfaceEvaluator(
        S0=100.0,
        strikes=K,
        maturities=T,
        market_prices_eu=true_prices,
        rates=r,
        dividends=q,
        is_call=is_call,
        bid_ask_spreads=np.full(len(K), 0.05),
    )

    for obj_name in ACTIVE_OBJECTIVES:
        res = levenberg_marquardt(_FastAdapter(ev, obj_name), DEFAULT_INITIAL_GUESS.copy(), max_iter=100)
        assert res.converged
        assert np.max(np.abs(res.optimal_theta - theta_true)) < 1e-4

    # Also verify MultiObjectiveCalibration matches L1 recovery and exposes evaluate_iv_exact
    multi_obj = MultiObjectiveCalibration(
        S0=100.0,
        strikes=K,
        maturities=T,
        market_prices=true_prices,
        rates=r,
        dividends=q,
        is_call=is_call,
        market_ivs=ev.market_ivs_eu,
        bid_ask_spreads=np.full(len(K), 0.05),
    )
    res_ref = levenberg_marquardt(
        _RefAdapter(multi_obj, ObjectiveType.DOLLAR_SSE),
        DEFAULT_INITIAL_GUESS.copy(),
        lower_bounds=DEFAULT_LOWER_BOUNDS,
        upper_bounds=DEFAULT_UPPER_BOUNDS,
        max_iter=100,
    )
    assert res_ref.converged
    iv_res, iv_loss = multi_obj.evaluate_iv_exact(res_ref.optimal_theta)
    assert iv_loss < 1e-8 and np.max(np.abs(iv_res)) < 1e-4


def test_synthetic_regime_configs_and_monte_carlo_smoke() -> None:
    assert len(SYNTHETIC_REGIMES) == 10
    assert not SYNTHETIC_REGIMES["R07_FellerViolation"].feller_condition_holds
    assert SYNTHETIC_REGIMES["R02_NormalSteady"].feller_condition_holds

    mc = run_monte_carlo(R=1, seed=123, verbose=False, max_iter=40)
    df = mc["results_df"]
    assert set(df["objective"]) == set(ACTIVE_OBJECTIVES)
    assert np.all(np.isfinite(df[["est_kappa", "est_theta", "est_sigma_v", "est_rho", "est_v0"]].to_numpy()))


def test_statistics_and_10regime_classifier(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    loss_a = rng.normal(1.0, 0.1, size=200)
    loss_b = rng.normal(1.2, 0.1, size=200)
    dm = diebold_mariano_test(loss_a, loss_b)
    assert dm["p_value"] < 0.05
    assert dm["mean_d"] < 0.0

    disp = parameter_dispersion(np.array([1.5, 0.04, 0.3, -0.7, 0.04]), np.array([2.0, 0.05, 0.4, -0.65, 0.05]))
    assert disp > 0.0

    jac = rng.normal(size=(20, 5))
    cond = jacobian_condition_number(jac)
    ident = identifiability_analysis(jac)
    assert np.isfinite(cond) and cond >= 1.0
    assert len(ident["singular_values"]) == 5

    feller_df = pd.DataFrame(
        {"kappa": [1.5, 0.5, 3.0], "theta_param": [0.04, 0.04, 0.01], "sigma_v": [0.3, 1.0, 0.2]}
    )
    feller_res = feller_condition_stats(feller_df)
    assert feller_res["feller_satisfied"].tolist() == [True, False, True]

    # Exercise 10-regime classifier on a tiny synthetic SPY+VIX time series
    dates = pd.bdate_range("2020-01-01", periods=100)
    spy_path = tmp_path / "spy.parquet"
    vix_path = tmp_path / "vix.parquet"
    spy_close = 300.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=100)))
    vix_close = np.full(100, 16.0)
    vix_close[50:55] = 38.0  # crisis days -> Emp_04_Acute_Crisis
    pd.DataFrame({"date": dates, "spy_close": spy_close}).to_parquet(spy_path, index=False)
    pd.DataFrame({"date": dates, "vix_close": vix_close}).to_parquet(vix_path, index=False)

    panel = build_10regime_panel(str(spy_path), str(vix_path))
    assert "Emp_04_Acute_Crisis" in set(panel["regime"])
    sampled = sample_stratified_dates(panel, n_days_per_regime=3, seed=42)
    assert not sampled.empty
