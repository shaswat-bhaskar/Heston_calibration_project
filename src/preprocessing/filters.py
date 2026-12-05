"""
Option Data Filter Pipeline.

Implements the 11-step sequential filter chain from Bakshi, Cao & Chen (1997)
with per-stage attrition tracking and out-of-the-money (OTM) surface selection.

References:
  - Bakshi, Cao & Chen (1997): maturity, moneyness, minimum price filters
  - Cont & Tankov (2004): liquidity filtering, no-arbitrage bounds

Design principle: all filter thresholds are parameterized via FilterConfig
to support sensitivity analysis.
"""

from typing import Tuple, Dict, Optional
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class FilterConfig:
    """
    Configurable option filtering thresholds for daily SPY chains.
    """
    # Filter 1: Zero/negative bid
    # (binary condition)
    
    # Filter 2: Crossed quotes
    # (binary condition)
    
    # Filter 3: Minimum price
    min_mid_price: float = 0.10  # BCC97 minimum quote threshold
    
    # Filter 4: Excessive bid-ask spread
    max_relative_spread: float = 0.50
    
    # Filter 5: Short maturity
    min_dte: float = 7.0
    
    # Filter 6: Long maturity
    max_dte: float = 365.0
    
    # Filter 7-8: Moneyness bounds (K/S)
    min_moneyness: float = 0.80
    max_moneyness: float = 1.20
    
    # Filter 9: No-arbitrage bounds (computed from r, q, tau)
    
    # Filter 10: Liquidity check
    require_volume_or_oi: bool = True  # Remove if volume=0 AND OI=0
    
    # Filter 11: Deterministic contract deduplication
    
    # OTM selection (keep OTM calls, OTM puts, and near-ATM options from both)
    select_otm_only: bool = True
    atm_band: float = 0.03
    
    # Minimum surface adequacy requirements
    min_maturities: int = 3
    min_strikes_per_maturity: int = 5
    min_total_contracts: int = 20


@dataclass
class FilterResult:
    """Tracks the outcome of the full filter pipeline for one day."""
    date: str = ""
    n_raw: int = 0
    
    # Per-filter removal counts
    n_removed_zero_bid: int = 0
    n_removed_crossed: int = 0
    n_removed_min_price: int = 0
    n_removed_spread: int = 0
    n_removed_short_maturity: int = 0
    n_removed_long_maturity: int = 0
    n_removed_moneyness: int = 0
    n_removed_no_arb: int = 0
    n_removed_vol_oi: int = 0
    n_removed_duplicates: int = 0
    n_removed_otm_selection: int = 0
    
    n_final: int = 0
    n_maturities: int = 0
    n_strikes_avg: float = 0.0
    surface_adequate: bool = False
    
    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}
    
    def summary_str(self) -> str:
        pct = 100 * (1 - self.n_final / max(self.n_raw, 1))
        return (f"{self.date}: {self.n_raw} -> {self.n_final} "
                f"({pct:.1f}% removed, {self.n_maturities} maturities, "
                f"adequate={self.surface_adequate})")


def apply_filter_pipeline(
    df: pd.DataFrame,
    config: Optional[FilterConfig] = None,
) -> Tuple[pd.DataFrame, FilterResult]:
    """
    Apply the complete 11-step filter pipeline to one day's option data.
    
    Args:
        df: DataFrame in canonical schema (from FastSPYOptionLoader)
        config: filter thresholds (defaults to FilterConfig())
    
    Returns:
        filtered_df: cleaned DataFrame
        result: FilterResult with per-filter attrition counts
    """
    if config is None:
        config = FilterConfig()
    
    result = FilterResult()
    result.date = df["quote_date"].iloc[0] if len(df) > 0 else ""
    result.n_raw = len(df)
    
    if len(df) == 0:
        return df, result
    
    # ---------------------------------------------------------------
    # Filter 1: Zero/negative bid
    # Reference: Universal in empirical options literature
    # ---------------------------------------------------------------
    mask = df["bid"] > 0
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_zero_bid = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 2: Crossed quotes (bid > ask)
    # Reference: Standard data-quality check
    # ---------------------------------------------------------------
    mask = df["ask"] >= df["bid"]
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_crossed = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 3: Minimum midpoint price
    # Reference: BCC97 exclude low-priced options; threshold $0.10
    # ---------------------------------------------------------------
    mask = df["mid"] >= config.min_mid_price
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_min_price = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 4: Excessive relative bid-ask spread
    # Reference: Cont & Tankov (2004); threshold 50% proposed
    # ---------------------------------------------------------------
    rel_spread = df["spread"] / np.maximum(df["mid"], 1e-8)
    mask = rel_spread <= config.max_relative_spread
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_spread = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 5: Short maturity (< 7 calendar days)
    # Reference: BCC97 exclude < 6 days
    # ---------------------------------------------------------------
    mask = df["dte"] >= config.min_dte
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_short_maturity = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 6: Long maturity (> 365 calendar days)
    # Reference: Proposed; Gatheral (2006) supports qualitatively
    # ---------------------------------------------------------------
    mask = df["dte"] <= config.max_dte
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_long_maturity = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 7-8: Moneyness bounds (0.80 ≤ K/S ≤ 1.20)
    # Reference: BCC97 report by moneyness categories; bounds proposed
    # ---------------------------------------------------------------
    mask = (df["moneyness"] >= config.min_moneyness) & (df["moneyness"] <= config.max_moneyness)
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_moneyness = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 9: No-arbitrage violations
    # Reference: Cont & Tankov (2004), standard no-arb bounds
    # Call ≥ max(0, S·e^{-qτ} - K·e^{-rτ})
    # Put  ≥ max(0, K·e^{-rτ} - S·e^{-qτ})
    # ---------------------------------------------------------------
    S = df["spot"].values
    K = df["strike"].values
    tau = df["tau"].values
    r = df["rate"].values
    q = df["div_yield"].values
    mid = df["mid"].values
    is_call = (df["option_type"] == "C").values
    
    # Forward and discount factors
    fwd = S * np.exp(-q * tau)
    disc_K = K * np.exp(-r * tau)
    
    # Lower bounds
    call_lower = np.maximum(0, fwd - disc_K)
    put_lower = np.maximum(0, disc_K - fwd)
    lower_bound = np.where(is_call, call_lower, put_lower)
    
    mask = mid >= lower_bound
    
    # Upper bounds: C <= S0*exp(-q*tau), P <= K*exp(-r*tau)
    call_upper = fwd
    put_upper = disc_K
    upper_bound = np.where(is_call, call_upper, put_upper)
    mask = mask & (mid <= upper_bound)
    
    n_before = len(df)
    df = df[mask].copy()
    result.n_removed_no_arb = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 10: Volume/OI filter
    # Reference: BCC97 implicitly filter for active contracts
    # ---------------------------------------------------------------
    if config.require_volume_or_oi:
        mask = (df["volume"] > 0) | (df["open_interest"] > 0)
        n_before = len(df)
        df = df[mask].copy()
        result.n_removed_vol_oi = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Filter 11: Duplicate removal
    # Keep one record per (quote_date, expire_date, strike, option_type)
    # ---------------------------------------------------------------
    n_before = len(df)
    df = df.drop_duplicates(
        subset=["quote_date", "expire_date", "strike", "option_type"],
        keep="first",
    )
    result.n_removed_duplicates = n_before - len(df)
    
    # ---------------------------------------------------------------
    # OTM Selection (Part C of design)
    # Keep: OTM calls (K/S > 1), OTM puts (K/S < 1),
    #        ATM from both (|K/S - 1| < atm_band)
    # Reference: Gatheral (2006); CBOE VIX methodology
    # ---------------------------------------------------------------
    if config.select_otm_only:
        m = df["moneyness"].values
        is_c = (df["option_type"] == "C").values
        is_p = (df["option_type"] == "P").values
        is_atm = np.abs(m - 1.0) < config.atm_band
        
        keep = (
            (is_c & (m >= 1.0))       |  # OTM calls
            (is_p & (m < 1.0))        |  # OTM puts
            is_atm                        # ATM: keep both C and P
        )
        n_before = len(df)
        df = df[keep].copy()
        result.n_removed_otm_selection = n_before - len(df)
    
    # ---------------------------------------------------------------
    # Surface adequacy check (Part C.5)
    # ---------------------------------------------------------------
    result.n_final = len(df)
    
    if len(df) > 0:
        n_mat = df["expire_date"].nunique()
        result.n_maturities = n_mat
        
        # Average strikes per maturity
        strikes_per_mat = df.groupby("expire_date")["strike"].nunique()
        result.n_strikes_avg = float(strikes_per_mat.mean())
        
        min_strikes = int(strikes_per_mat.min()) if len(strikes_per_mat) > 0 else 0
        
        result.surface_adequate = (
            n_mat >= config.min_maturities
            and min_strikes >= config.min_strikes_per_maturity
            and len(df) >= config.min_total_contracts
        )
    
    return df, result


def build_attrition_table(results: list) -> pd.DataFrame:
    """
    Aggregate filter-by-filter observation attrition across a list of FilterResult objects.
    """
    rows = [r.to_dict() for r in results]
    df = pd.DataFrame(rows)
    
    # Compute aggregate statistics
    summary = pd.DataFrame({
        "filter": [
            "Raw",
            "F1: Zero/negative bid",
            "F2: Crossed quotes",
            "F3: Minimum price ($0.10)",
            "F4: Excessive spread (>50%)",
            "F5: Short maturity (<7d)",
            "F6: Long maturity (>365d)",
            "F7-8: Moneyness (0.80-1.20)",
            "F9: No-arbitrage violation",
            "F10: Volume/OI",
            "F11: Duplicates",
            "OTM selection",
            "Final clean",
        ],
        "total_removed": [
            0,
            df["n_removed_zero_bid"].sum(),
            df["n_removed_crossed"].sum(),
            df["n_removed_min_price"].sum(),
            df["n_removed_spread"].sum(),
            df["n_removed_short_maturity"].sum(),
            df["n_removed_long_maturity"].sum(),
            df["n_removed_moneyness"].sum(),
            df["n_removed_no_arb"].sum(),
            df["n_removed_vol_oi"].sum(),
            df["n_removed_duplicates"].sum(),
            df["n_removed_otm_selection"].sum(),
            0,
        ],
        "mean_daily_removed": [
            0,
            df["n_removed_zero_bid"].mean(),
            df["n_removed_crossed"].mean(),
            df["n_removed_min_price"].mean(),
            df["n_removed_spread"].mean(),
            df["n_removed_short_maturity"].mean(),
            df["n_removed_long_maturity"].mean(),
            df["n_removed_moneyness"].mean(),
            df["n_removed_no_arb"].mean(),
            df["n_removed_vol_oi"].mean(),
            df["n_removed_duplicates"].mean(),
            df["n_removed_otm_selection"].mean(),
            0,
        ],
    })
    
    total_raw = df["n_raw"].sum()
    total_final = df["n_final"].sum()
    summary.loc[0, "total_removed"] = total_raw
    summary.loc[len(summary)-1, "total_removed"] = total_final
    
    summary["pct_of_raw"] = 100 * summary["total_removed"] / max(total_raw, 1)
    summary.loc[0, "pct_of_raw"] = 100.0
    summary.loc[len(summary)-1, "pct_of_raw"] = 100 * total_final / max(total_raw, 1)
    
    # Metadata
    n_adequate = sum(1 for r in results if r.surface_adequate)
    n_days = len(results)
    
    print(f"\n=== Data Attrition Summary ===")
    print(f"  Total raw observations: {total_raw:,}")
    print(f"  Total after filtering:  {total_final:,} ({100*total_final/max(total_raw,1):.1f}% retained)")
    print(f"  Trading days: {n_days}")
    print(f"  Days with adequate surface: {n_adequate} ({100*n_adequate/max(n_days,1):.1f}%)")
    print(f"  Days with inadequate surface: {n_days - n_adequate}")
    
    return summary
