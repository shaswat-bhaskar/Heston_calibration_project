"""
Synthetic Heston Option Surface Generator.

Generates true European Heston option prices on a controlled grid of
strikes and maturities, using the EXISTING pricing engine.

No second Heston pricer is implemented here. This module is purely a
wrapper that:
  1. Defines a (K, T) grid
  2. Evaluates C_true_i = HestonPrice(S0, K_i, T_i, r, q, Theta_true)
  3. Computes BS implied vols of the true prices (for evaluation)
  4. Computes BS vegas of the true prices (for L3)
"""

import numpy as np
from typing import Dict, Any, List

from src.pricing.heston_price import heston_price_fixed_quad
from src.utils.quadrature import get_gauss_legendre_nodes_weights
from src.calibration.objectives import _bs_vega, _bs_iv_from_price


def build_synthetic_surface(
    S0: float = 100.0,
    r: float = 0.02,
    q: float = 0.015,
    true_params: np.ndarray = None,
    moneyness_grid: np.ndarray = None,
    maturity_grid: np.ndarray = None,
    n_quad: int = 64,
) -> Dict[str, Any]:
    """
    Build a synthetic European option surface from known Heston parameters.
    
    Parameter ordering (consistent with project):
        theta = [kappa, theta_long, sigma_v, rho, v0]
    
    Args:
        S0: spot price
        r: risk-free rate (constant for all contracts)
        q: continuous dividend yield (constant)
        true_params: [kappa, theta, sigma_v, rho, v0] — the KNOWN truth
        moneyness_grid: K/S0 values (default: [0.90, 0.95, 1.00, 1.05, 1.10])
        maturity_grid: maturities in years (default: [0.25, 0.50, 1.00])
        n_quad: quadrature nodes
        
    Returns:
        dict with strikes, maturities, true_prices, true_ivs, true_vegas,
        rates, dividends, is_call, and metadata.
    """
    if true_params is None:
        # Default: realistic Heston parameters
        true_params = np.array([2.50, 0.040, 0.45, -0.65, 0.035])
    
    if moneyness_grid is None:
        moneyness_grid = np.array([0.90, 0.95, 1.00, 1.05, 1.10])
    
    if maturity_grid is None:
        maturity_grid = np.array([0.25, 0.50, 1.00])
    
    kappa, theta_long, sigma_v, rho, v0 = true_params
    
    # Build the (K, T) grid — OTM calls for K >= S0, OTM puts for K < S0
    strikes_list = []
    maturities_list = []
    is_call_list = []
    
    for T in maturity_grid:
        for m in moneyness_grid:
            K = S0 * m
            strikes_list.append(K)
            maturities_list.append(T)
            # OTM convention: call for K >= S0, put for K < S0
            is_call_list.append(m >= 1.0)
    
    strikes = np.array(strikes_list, dtype=np.float64)
    maturities = np.array(maturities_list, dtype=np.float64)
    is_call = np.array(is_call_list, dtype=bool)
    N = len(strikes)
    
    rates = np.full(N, r, dtype=np.float64)
    dividends = np.full(N, q, dtype=np.float64)
    
    # Quadrature nodes
    nodes, weights = get_gauss_legendre_nodes_weights(n_quad, a=1e-4, b=150.0)
    
    # ---- Compute true prices using EXISTING pricer ----
    true_prices = np.zeros(N, dtype=np.float64)
    for i in range(N):
        call_price = heston_price_fixed_quad(
            S0=S0, K=strikes[i], T=maturities[i], r=r, q=q,
            kappa=kappa, theta=theta_long, sigma_v=sigma_v, rho=rho, v0=v0,
            nodes=nodes, weights=weights, is_call=True,
        )
        if is_call[i]:
            true_prices[i] = call_price
        else:
            # Put via parity: P = C - S*exp(-qT) + K*exp(-rT)
            disc_S = S0 * np.exp(-q * maturities[i])
            disc_K = strikes[i] * np.exp(-r * maturities[i])
            true_prices[i] = call_price - disc_S + disc_K
    
    # ---- Compute BS implied vols of the true prices ----
    true_ivs = np.zeros(N, dtype=np.float64)
    iv_inversion_failed = []
    for i in range(N):
        iv = _bs_iv_from_price(
            true_prices[i], S0, strikes[i], maturities[i],
            r, q, bool(is_call[i]),
        )
        if iv <= 0.01 or iv >= 4.99:
            iv_inversion_failed.append(i)
        true_ivs[i] = iv
    
    # ---- Compute BS vegas (convention: dC/d(sigma), per 1.0 vol unit) ----
    true_vegas = np.zeros(N, dtype=np.float64)
    for i in range(N):
        true_vegas[i] = _bs_vega(
            S0, strikes[i], maturities[i], r, q, true_ivs[i]
        )
    
    return {
        "S0": S0,
        "r": r,
        "q": q,
        "true_params": true_params.copy(),
        "strikes": strikes,
        "maturities": maturities,
        "is_call": is_call,
        "rates": rates,
        "dividends": dividends,
        "true_prices": true_prices,
        "true_ivs": true_ivs,
        "true_vegas": true_vegas,
        "moneyness_grid": moneyness_grid,
        "maturity_grid": maturity_grid,
        "N": N,
        "iv_inversion_failed": iv_inversion_failed,
    }
