"""
Noise Models for Synthetic Heston Option Surfaces.

Adds calibrated market noise to clean Heston prices and constructs
synthetic bid-ask spreads needed by L5.

Noise model for pilot:
  epsilon_i ~ N(0, sigma_noise^2)   (additive Gaussian)
  C_obs_i = max(C_true_i + epsilon_i, floor)

Bid-ask spread model for pilot:
  spread_i = spread_fraction * C_obs_i   (proportional)
  Bid_i = C_obs_i - spread_i / 2
  Ask_i = C_obs_i + spread_i / 2

DOCUMENTATION: These are intentionally simple synthetic noise mechanisms
used ONLY for Monte Carlo testing of the objective-function framework.
They do NOT represent the true microstructure of SPY options.
"""

import numpy as np
from typing import Dict, Any


def add_gaussian_price_noise(
    surface: Dict[str, Any],
    sigma_noise: float = 0.01,
    rng: np.random.Generator = None,
    price_floor: float = 0.001,
) -> Dict[str, Any]:
    """
    Add i.i.d. Gaussian noise to true option prices.
    
    Noise model:
        epsilon_i ~ N(0, sigma_noise^2)
        C_obs_i = max(C_true_i + epsilon_i, price_floor)
    
    The price_floor prevents nonsensical negative prices.
    
    Args:
        surface: dict from build_synthetic_surface()
        sigma_noise: std dev of additive noise (in dollar terms)
        rng: numpy random Generator (for reproducibility)
        price_floor: minimum observed price
        
    Returns:
        Updated surface dict with obs_prices, noise_realization, n_floored
    """
    if rng is None:
        rng = np.random.default_rng()
    
    N = surface["N"]
    true_prices = surface["true_prices"]
    
    # Draw noise
    epsilon = rng.normal(0.0, sigma_noise, size=N)
    raw_obs = true_prices + epsilon
    
    # Floor to prevent negative prices
    n_floored = int(np.sum(raw_obs < price_floor))
    obs_prices = np.maximum(raw_obs, price_floor)
    
    surface = dict(surface)  # shallow copy to avoid mutating original
    surface["obs_prices"] = obs_prices
    surface["noise_realization"] = epsilon
    surface["sigma_noise"] = sigma_noise
    surface["n_floored"] = n_floored
    surface["noise_model"] = f"Gaussian(0, {sigma_noise}^2), floor={price_floor}"
    
    return surface


def add_synthetic_spreads(
    surface: Dict[str, Any],
    spread_fraction: float = 0.02,
    min_spread: float = 0.01,
) -> Dict[str, Any]:
    """
    Construct synthetic bid-ask spreads around observed prices.
    
    Spread model:
        spread_i = max(spread_fraction * C_obs_i, min_spread)
        Bid_i = C_obs_i - spread_i / 2
        Ask_i = C_obs_i + spread_i / 2
    
    Verifies: Bid > 0, Ask > Bid.
    
    DOCUMENTATION: This is a synthetic proportional spread used ONLY
    for testing the L5 (spread-weighted) objective function. It does
    NOT model the true SPY option bid-ask distribution.
    
    Args:
        surface: dict with obs_prices already set
        spread_fraction: proportional spread (0.02 = 2%)
        min_spread: minimum absolute spread
        
    Returns:
        Updated surface dict with bid, ask, spread arrays
    """
    obs_prices = surface["obs_prices"]
    
    spreads = np.maximum(spread_fraction * obs_prices, min_spread)
    bids = obs_prices - spreads / 2
    asks = obs_prices + spreads / 2
    
    # Safety: ensure bid > 0
    bids = np.maximum(bids, 0.001)
    
    surface = dict(surface)
    surface["bid"] = bids
    surface["ask"] = asks
    surface["spread"] = spreads
    surface["spread_fraction"] = spread_fraction
    surface["spread_model"] = f"proportional({spread_fraction}), min={min_spread}"
    
    return surface


def compute_obs_ivs(surface: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute BS implied vols of the noisy observed prices.
    Needed for L4 (IV MSE).
    
    Records failed inversions rather than silently dropping.
    """
    from src.calibration.objectives import _bs_iv_from_price
    
    S0 = surface["S0"]
    r = surface["r"]
    q = surface["q"]
    obs_prices = surface["obs_prices"]
    strikes = surface["strikes"]
    maturities = surface["maturities"]
    is_call = surface["is_call"]
    N = surface["N"]
    
    obs_ivs = np.zeros(N, dtype=np.float64)
    iv_failures = []
    
    for i in range(N):
        iv = _bs_iv_from_price(
            obs_prices[i], S0, strikes[i], maturities[i],
            r, q, bool(is_call[i]),
        )
        if iv <= 0.011 or iv >= 4.99:
            iv_failures.append(i)
        obs_ivs[i] = iv
    
    surface = dict(surface)
    surface["obs_ivs"] = obs_ivs
    surface["iv_inversion_failures"] = iv_failures
    surface["n_iv_failures"] = len(iv_failures)
    
    return surface
