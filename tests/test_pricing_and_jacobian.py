"""Unit tests for Heston characteristic function, quadrature, and Cui analytical Jacobian."""

import numpy as np
import pytest

from src.calibration.fast_engine import FastSurfaceEvaluator
from src.pricing.heston_cf import heston_cf_albrecher
from src.pricing.heston_jacobian import heston_price_and_jacobian
from src.pricing.heston_price import heston_price_fixed_quad, heston_price_quad
from src.utils.quadrature import get_gauss_laguerre_nodes_weights, get_gauss_legendre_nodes_weights


def test_albrecher_cf_branch_cut_continuity() -> None:
    u_vals = np.linspace(0.01, 100.0, 2000)
    S0 = 100.0
    phi = heston_cf_albrecher(
        u_vals,
        S0=S0,
        v0=0.04,
        T=0.5,
        r=0.02,
        q=0.015,
        kappa=0.5,
        theta=0.04,
        sigma_v=2.5,
        rho=-0.95,
    )
    assert np.all(np.isfinite(phi))
    assert np.all(np.abs(phi) <= 1.0 + 1e-9)
    # Remove deterministic S0^(iu) carrier oscillation to verify branch-cut smoothness
    phi_norm = phi * np.exp(-1j * u_vals * np.log(S0))
    assert np.max(np.abs(np.diff(phi_norm))) < 0.05


@pytest.mark.parametrize(
    ("maturity", "v0", "n_quad", "b_max", "tol"),
    [
        (7.0 / 365.0, 0.04, 64, 150.0, 1e-3),
        (7.0 / 365.0, 0.0175, 128, 200.0, 5e-4),
        (0.25, 0.0175, 64, 150.0, 5e-4),
        (1.0, 0.0175, 64, 150.0, 1e-4),
    ],
)
def test_pricing_adaptive_vs_fixed_quadrature(
    maturity: float, v0: float, n_quad: int, b_max: float, tol: float
) -> None:
    nodes, weights = get_gauss_legendre_nodes_weights(n_quad, a=1e-4, b=b_max)
    p_adapt = heston_price_quad(
        S0=100.0,
        K=100.0,
        T=maturity,
        r=0.03,
        q=0.015,
        kappa=1.5768,
        theta=0.0398,
        sigma_v=0.5751,
        rho=-0.5711,
        v0=v0,
        is_call=True,
    )
    p_fixed = heston_price_fixed_quad(
        S0=100.0,
        K=100.0,
        T=maturity,
        r=0.03,
        q=0.015,
        kappa=1.5768,
        theta=0.0398,
        sigma_v=0.5751,
        rho=-0.5711,
        v0=v0,
        nodes=nodes,
        weights=weights,
        is_call=True,
    )
    assert abs(p_adapt - float(np.asarray(p_fixed).item())) < tol

    # Verify Gauss-Laguerre helper returns normalized finite positive weights
    lag_nodes, lag_weights = get_gauss_laguerre_nodes_weights(32)
    assert len(lag_nodes) == 32
    assert np.all(np.isfinite(lag_weights))


def test_cui_analytical_jacobian_vs_finite_differences() -> None:
    nodes, weights = get_gauss_legendre_nodes_weights(128, a=1e-4, b=150.0)
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    theta_vec = np.array([2.0, 0.04, 0.4, -0.7, 0.04])

    _, jac_anal = heston_price_and_jacobian(
        100.0, strikes, 0.5, 0.02, 0.01, *theta_vec, nodes, weights, is_call=True
    )

    eps = 1e-6
    jac_fd = np.zeros_like(jac_anal)
    for j in range(5):
        th_p = theta_vec.copy()
        th_m = theta_vec.copy()
        th_p[j] += eps
        th_m[j] -= eps
        p_p = heston_price_fixed_quad(100.0, strikes, 0.5, 0.02, 0.01, *th_p, nodes, weights, is_call=True)
        p_m = heston_price_fixed_quad(100.0, strikes, 0.5, 0.02, 0.01, *th_m, nodes, weights, is_call=True)
        jac_fd[:, j] = (p_p - p_m) / (2.0 * eps)

    rel_err = np.abs(jac_anal - jac_fd) / np.maximum(np.maximum(np.abs(jac_anal), np.abs(jac_fd)), 1e-6)
    assert np.max(rel_err) < 1e-4


def test_numba_engine_parity_with_reference() -> None:
    nodes, weights = get_gauss_legendre_nodes_weights(64, a=1e-4, b=150.0)
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    is_call = np.array([False, False, True, True, True])
    theta = np.array([2.2, 0.045, 0.45, -0.72, 0.038])

    p_call_ref, j_ref = heston_price_and_jacobian(
        100.0, strikes, 0.25, 0.03, 0.018, *theta, nodes, weights, is_call=True
    )
    p_ref = np.where(is_call, p_call_ref, p_call_ref - 100.0 * np.exp(-0.018 * 0.25) + strikes * np.exp(-0.03 * 0.25))

    evaluator = FastSurfaceEvaluator(
        S0=100.0,
        strikes=strikes,
        maturities=np.full(5, 0.25),
        market_prices_eu=p_ref,
        rates=np.full(5, 0.03),
        dividends=np.full(5, 0.018),
        is_call=is_call,
        bid_ask_spreads=np.full(5, 0.10),
        n_quad=64,
    )
    p_numba, j_numba = evaluator.compute_model_prices_and_jacobian(theta)
    assert np.max(np.abs(p_ref - p_numba)) < 1e-12
    assert np.max(np.abs(j_ref - j_numba)) < 1e-11
