"""
De-Americanization Module for SPY Options.

Converts American option market prices to pseudo-European prices by
subtracting the estimated early-exercise premium (EEP).

Method:
  For each option i with market-implied volatility σᵢ:
    1. Price as European via Black-Scholes: C_EU(σᵢ)
    2. Price as American via CRR binomial tree: C_AM(σᵢ)
    3. EEP_i = C_AM(σᵢ) - C_EU(σᵢ) ≥ 0
    4. Pseudo-European price = C_mkt_AM - EEP_i

References:
  - Burkovska, O., Gass, M., Glau, K., Mahlstedt, M., Schoutens, W., & Wohlmuth, B. (2018).
    "Calibration to American options: numerical investigation of the de-Americanization method",
    Quantitative Finance, 18(7), 1091-1113.
  - Cox, Ross & Rubinstein (1979): CRR binomial tree

This is a preprocessing step (applied once per day outside calibration).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def _black_scholes_price(
    S: float, K: float, tau: float, r: float, q: float, sigma: float,
    is_call: bool,
) -> float:
    """
    Black-Scholes European option price.
    
    Args:
        S: spot price
        K: strike price
        tau: time to expiry in years
        r: risk-free rate (continuous, decimal)
        q: dividend yield (continuous, decimal)
        sigma: volatility
        is_call: True for call, False for put
    """
    if tau <= 1e-10 or sigma <= 1e-10:
        if is_call:
            return max(S * np.exp(-q * tau) - K * np.exp(-r * tau), 0.0)
        else:
            return max(K * np.exp(-r * tau) - S * np.exp(-q * tau), 0.0)
    
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    
    if is_call:
        return float(S * np.exp(-q * tau) * norm.cdf(d1) -
                      K * np.exp(-r * tau) * norm.cdf(d2))
    else:
        return float(K * np.exp(-r * tau) * norm.cdf(-d2) -
                      S * np.exp(-q * tau) * norm.cdf(-d1))


def _crr_american_price(
    S: float, K: float, tau: float, r: float, q: float, sigma: float,
    is_call: bool, n_steps: int = 500,
) -> float:
    """
    Cox-Ross-Rubinstein binomial tree for American option pricing.
    
    Uses the standard CRR parameterization:
        dt = tau / n_steps
        u  = exp(sigma * sqrt(dt))
        d  = 1 / u
        p  = (exp((r - q) * dt) - d) / (u - d)
    
    Args:
        S: spot price
        K: strike price
        tau: time to expiry in years
        r: risk-free rate (continuous, decimal)
        q: dividend yield (continuous, decimal)
        sigma: volatility
        is_call: True for call, False for put
        n_steps: number of tree steps (500 is accurate to ~$0.001)
    
    Returns:
        American option price
    """
    if tau <= 1e-10 or sigma <= 1e-10:
        if is_call:
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)
    
    dt = tau / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    
    # Check for valid probability
    if p <= 0 or p >= 1:
        # Fallback: return BS price (EEP will be 0)
        return _black_scholes_price(S, K, tau, r, q, sigma, is_call)
    
    # Build terminal asset prices
    # S * u^j * d^(n-j) for j = 0, 1, ..., n_steps
    j = np.arange(n_steps + 1, dtype=np.float64)
    S_terminal = S * (u ** (2 * j - n_steps))
    
    # Terminal payoffs
    if is_call:
        V = np.maximum(S_terminal - K, 0.0)
    else:
        V = np.maximum(K - S_terminal, 0.0)
    
    # Backward induction with early exercise check
    for i in range(n_steps - 1, -1, -1):
        # Continuation value
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        
        # Asset prices at this step
        S_i = S * (u ** (2 * np.arange(i + 1, dtype=np.float64) - i))
        
        # Early exercise value
        if is_call:
            exercise = np.maximum(S_i - K, 0.0)
        else:
            exercise = np.maximum(K - S_i, 0.0)
        
        # American: max of continuation and exercise
        V = np.maximum(V, exercise)
    
    return float(V[0])


def compute_eep(
    S: float, K: float, tau: float, r: float, q: float, sigma: float,
    is_call: bool, n_steps: int = 500,
) -> float:
    """
    Compute the early-exercise premium for a single option.
    
    EEP = C_AM(σ) - C_EU(σ) ≥ 0
    
    Returns:
        EEP (non-negative float)
    """
    p_eu = _black_scholes_price(S, K, tau, r, q, sigma, is_call)
    p_am = _crr_american_price(S, K, tau, r, q, sigma, is_call, n_steps)
    return max(p_am - p_eu, 0.0)


def deamericanize_daily(
    df: pd.DataFrame,
    n_steps: int = 500,
    sigma_col: str = "implied_volatility",
) -> pd.DataFrame:
    """
    De-Americanize all options in a daily DataFrame.
    
    For each option, computes the EEP at the market-implied volatility
    and subtracts it from the midpoint price to obtain a pseudo-European price.
    
    Adds columns:
        - eep:           estimated early-exercise premium
        - mid_european:  pseudo-European midpoint price (mid - eep)
        - eep_pct:       EEP as percentage of mid price
    
    Args:
        df: daily DataFrame in canonical schema
        n_steps: CRR tree steps (500 recommended)
        sigma_col: column containing implied volatility
    
    Returns:
        DataFrame with added de-Americanization columns
    """
    if df.empty:
        df["eep"] = []
        df["mid_european"] = []
        df["eep_pct"] = []
        return df
    
    df = df.copy()
    
    eeps = np.zeros(len(df))
    
    for idx in range(len(df)):
        row = df.iloc[idx]
        
        S = float(row["spot"])
        K = float(row["strike"])
        tau = float(row["tau"])
        r = float(row["rate"])
        q = float(row["div_yield"])
        sigma = float(row[sigma_col])
        is_call = (row["option_type"] == "C")
        
        # Skip if any input is invalid
        if (np.isnan(S) or np.isnan(K) or np.isnan(tau) or
            np.isnan(r) or np.isnan(q) or np.isnan(sigma) or
            tau <= 0 or sigma <= 0 or S <= 0 or K <= 0):
            eeps[idx] = 0.0
            continue
        
        try:
            eeps[idx] = compute_eep(S, K, tau, r, q, sigma, is_call, n_steps)
        except Exception:
            eeps[idx] = 0.0
    
    df["eep"] = eeps
    df["mid_european"] = np.maximum(df["mid"] - df["eep"], 1e-6)
    df["eep_pct"] = 100 * df["eep"] / np.maximum(df["mid"], 1e-8)
    
    return df


def deamericanize_daily_vectorized(
    df: pd.DataFrame,
    n_steps: int = 200,
    sigma_col: str = "implied_volatility",
) -> pd.DataFrame:
    """
    De-Americanize all surviving contracts in a daily DataFrame via n_steps CRR trees.

    Evaluates CRR American minus Black-Scholes European premia across every valid
    contract (puts and calls alike, avoiding heuristic skips near-the-money or under
    dividend-paying underlyings). For large panels, prefer the Numba implementation
    `compute_eep_array_numba` in `src.calibration.fast_engine`.
    """
    if df.empty:
        df["eep"] = []
        df["mid_european"] = []
        df["eep_pct"] = []
        return df

    df = df.copy()
    is_call = (df["option_type"] == "C").values
    eeps = np.zeros(len(df), dtype=np.float64)

    for idx in range(len(df)):
        row = df.iloc[idx]
        S = float(row["spot"])
        K = float(row["strike"])
        tau = float(row["tau"])
        r = float(row["rate"])
        q = float(row["div_yield"])
        sigma = float(row[sigma_col])
        ic = bool(is_call[idx])

        if (np.isnan(S) or np.isnan(K) or np.isnan(tau) or
            np.isnan(r) or np.isnan(q) or np.isnan(sigma) or
            tau <= 0 or sigma <= 0 or S <= 0 or K <= 0):
            continue

        try:
            eeps[idx] = compute_eep(S, K, tau, r, q, sigma, ic, n_steps)
        except Exception:
            pass

    df["eep"] = eeps
    df["mid_european"] = np.maximum(df["mid"] - df["eep"], 1e-6)
    df["eep_pct"] = 100 * df["eep"] / np.maximum(df["mid"], 1e-8)
    return df
