"""
10-Regime Empirical Classification and Stratified Sampling for SPY.

Constructs an econometrically rigorous 10-regime daily panel across 2014-2025
using SPY prices, VIX levels, realized volatility, volatility-of-volatility,
and trend momentum.

Provides stratified sampling to select representative dates per regime for
memory-safe calibration without running out of RAM.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def build_10regime_panel(
    spy_parquet_path: str,
    vix_parquet_path: str,
) -> pd.DataFrame:
    """
    Build daily 10-regime classification panel across 2014-2025.
    
    Returns:
        DataFrame with date, market variables, and assigned empirical regime.
    """
    spy = pd.read_parquet(spy_parquet_path).copy()
    vix = pd.read_parquet(vix_parquet_path).copy()
    
    spy["date"] = pd.to_datetime(spy["date"]).dt.strftime("%Y-%m-%d")
    vix["date"] = pd.to_datetime(vix["date"]).dt.strftime("%Y-%m-%d")
    
    panel = spy[["date", "spy_close"]].merge(
        vix[["date", "vix_close"]], on="date", how="inner"
    )
    panel = panel.sort_values("date").reset_index(drop=True)
    
    # 1. Log returns and trends
    panel["log_ret"] = np.log(panel["spy_close"] / panel["spy_close"].shift(1))
    panel["ret_5d"] = panel["spy_close"] / panel["spy_close"].shift(5) - 1.0
    panel["ret_20d"] = panel["spy_close"] / panel["spy_close"].shift(20) - 1.0
    panel["ret_60d"] = panel["spy_close"] / panel["spy_close"].shift(60) - 1.0
    
    # 2. Realized volatility (annualized)
    panel["realized_vol_20d"] = panel["log_ret"].rolling(20, min_periods=15).std() * np.sqrt(252)
    panel["realized_vol_60d"] = panel["log_ret"].rolling(60, min_periods=30).std() * np.sqrt(252)
    
    # 3. VIX dynamics
    panel["vix_chg_5d"] = panel["vix_close"] - panel["vix_close"].shift(5)
    panel["vix_max_20d"] = panel["vix_close"].rolling(20, min_periods=10).max()
    panel["vix_drawdown_from_peak"] = (panel["vix_close"] - panel["vix_max_20d"]) / np.maximum(panel["vix_max_20d"], 1e-4)
    
    # 4. Volatility-of-Volatility proxy: rolling std of log(VIX) changes
    panel["log_vix_ret"] = np.log(panel["vix_close"] / panel["vix_close"].shift(1))
    panel["vol_of_vol_20d"] = panel["log_vix_ret"].rolling(20, min_periods=15).std() * np.sqrt(252)
    vov_threshold = panel["vol_of_vol_20d"].quantile(0.85)
    
    # 5. Multi-criteria classification (hierarchical priority order)
    def assign_regime(row):
        vix = row["vix_close"]
        r5 = row["ret_5d"]
        r20 = row["ret_20d"]
        r60 = row["ret_60d"]
        rv20 = row["realized_vol_20d"]
        vix_chg5 = row["vix_chg_5d"]
        vix_dd = row["vix_drawdown_from_peak"]
        vov = row["vol_of_vol_20d"]
        
        # Priority 1: Acute Crisis (panic spike)
        if vix >= 32.0 or (vix >= 28.0 and r5 <= -0.04):
            return "Emp_04_Acute_Crisis"
        
        # Priority 2: Volatility Expansion Shock (sudden upward surge)
        if vix_chg5 >= 6.0 and vix >= 20.0:
            return "Emp_10_Vol_Expansion_Shock"
        
        # Priority 3: Post-Crisis Recovery (rapid drop from peak + positive equity bounce)
        if vix_dd <= -0.22 and r20 >= 0.03 and 16.0 <= vix <= 28.0:
            return "Emp_05_PostCrisis_Recovery"
            
        # Priority 4: Persistent Bear Downtrend
        if r60 <= -0.06 and vix >= 20.0:
            return "Emp_07_Bear_Downtrend"
            
        # Priority 5: High Vol-of-Vol Stress
        if vov >= vov_threshold and vix >= 18.0:
            return "Emp_06_High_Vol_of_Vol"
            
        # Priority 6: Elevated Uncertainty
        if 19.0 < vix <= 28.0:
            return "Emp_03_Elevated_Tension"
            
        # Priority 7: High Realized Volatility
        if rv20 >= 0.22 and vix >= 17.0:
            return "Emp_08_High_Realized_Vol"
            
        # Priority 8: Ultra-Low Volatility / Complacency
        if vix < 13.0 and r60 >= 0.02:
            return "Emp_01_LowVol_Bull"
            
        # Priority 9: Extreme Volatility Compression
        if rv20 <= 0.08 and vix <= 14.0:
            return "Emp_09_Extreme_Compression"
            
        # Priority 10: Standard Equilibrium Steady Market
        if 13.0 <= vix <= 19.0:
            return "Emp_02_Normal_Steady"
            
        return "Emp_02_Normal_Steady"

    panel["regime"] = panel.apply(assign_regime, axis=1)
    return panel


def sample_stratified_dates(
    panel: pd.DataFrame,
    n_days_per_regime: int = 15,
    min_date: str = "2014-01-01",
    max_date: str = "2025-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Selects balanced, temporally spaced dates for each empirical regime.
    
    Args:
        panel: DataFrame from build_10regime_panel
        n_days_per_regime: number of dates to sample per regime
        min_date: earliest date to consider
        max_date: latest date to consider
        seed: random seed for reproducibility
        
    Returns:
        DataFrame with selected dates and regime metadata.
    """
    rng = np.random.RandomState(seed)
    valid = panel[(panel["date"] >= min_date) & (panel["date"] <= max_date)].copy()
    
    sampled_dfs = []
    regimes = sorted(valid["regime"].unique())
    
    for reg in regimes:
        sub = valid[valid["regime"] == reg].sort_values("date")
        n_available = len(sub)
        
        if n_available <= n_days_per_regime:
            sampled_dfs.append(sub)
        else:
            # Systematic equidistant sampling across time to ensure multi-year representation
            indices = np.linspace(0, n_available - 1, n_days_per_regime, dtype=int)
            sampled_dfs.append(sub.iloc[indices])
            
    result = pd.concat(sampled_dfs, ignore_index=True)
    result = result.sort_values("date").reset_index(drop=True)
    return result
