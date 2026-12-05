"""
Put-Call Parity Cross-Check for Implied Dividend Yield.

Optional utility: compares the trailing-dividend q from external data
against the put-call-parity-implied q for validation.

NOT used in the main calibration pipeline — the primary q comes from
the external SPY dividend yield Parquet file.

Reference: Christoffersen, Heston & Jacobs (2009).
"""

import numpy as np
import pandas as pd


def pcp_implied_dividend(
    df_day: pd.DataFrame,
    atm_band: float = 0.03,
) -> dict:
    """
    Extract put-call-parity-implied dividend yield from ATM pairs.
    
    For each maturity with matched ATM call/put pairs:
        C - P = S0 * exp(-q*T) - K * exp(-r*T)
        => q(T) = -1/T * ln((C - P + K * exp(-r*T)) / S0)
    
    Args:
        df_day: daily DataFrame in canonical schema (must have spot, rate, etc.)
        atm_band: moneyness band for ATM selection (|K/S - 1| < band)
        
    Returns:
        dict with keys: 'external_q', 'implied_q_by_maturity', 'mean_implied_q'
    """
    if df_day.empty:
        return {"external_q": np.nan, "implied_q_by_maturity": {}, "mean_implied_q": np.nan}
    
    S0 = float(df_day["spot"].iloc[0])
    external_q = float(df_day["div_yield"].iloc[0])
    
    implied_qs = {}
    
    for tau_val, group in df_day.groupby("tau"):
        if tau_val <= 0.01:  # skip very short maturities
            continue
            
        calls = group[group["option_type"] == "C"]
        puts = group[group["option_type"] == "P"]
        
        # Find matched ATM strikes
        common_strikes = np.intersect1d(calls["strike"].values, puts["strike"].values)
        if len(common_strikes) == 0:
            continue
        
        # Keep only ATM strikes
        moneyness = common_strikes / S0
        atm_mask = np.abs(moneyness - 1.0) < atm_band
        atm_strikes = common_strikes[atm_mask]
        
        if len(atm_strikes) == 0:
            continue
        
        # Use the strike closest to S0
        best_K = atm_strikes[np.argmin(np.abs(atm_strikes - S0))]
        
        c_row = calls[calls["strike"] == best_K].iloc[0]
        p_row = puts[puts["strike"] == best_K].iloc[0]
        
        c_mid = float(c_row["mid"])
        p_mid = float(p_row["mid"])
        r_val = float(c_row["rate"])
        
        disc_K = best_K * np.exp(-r_val * tau_val)
        numerator = c_mid - p_mid + disc_K
        
        if numerator > 0 and S0 > 0:
            q_implied = -(1.0 / tau_val) * np.log(numerator / S0)
            q_implied = float(np.clip(q_implied, -0.02, 0.08))
            implied_qs[round(tau_val, 4)] = q_implied
    
    mean_q = np.mean(list(implied_qs.values())) if implied_qs else np.nan
    
    return {
        "external_q": external_q,
        "implied_q_by_maturity": implied_qs,
        "mean_implied_q": mean_q,
        "n_maturities_matched": len(implied_qs),
    }
