"""Unit tests for option filtering, CRR de-Americanization, parity check, and BS IV inversion."""

import numpy as np
import pandas as pd

from src.calibration.fast_engine import bs_iv_array, bs_price_scalar, compute_eep_array_numba
from src.preprocessing.deamericanize import compute_eep, deamericanize_daily_vectorized
from src.preprocessing.filters import FilterConfig, apply_filter_pipeline, build_attrition_table
from src.preprocessing.forward_curve import pcp_implied_dividend


def _build_mock_option_chain() -> pd.DataFrame:
    S0 = 100.0
    rows = []
    # Valid OTM grid: 3 maturities x 5 strikes
    for exp_date, dte in [("2024-02-16", 30.0), ("2024-04-19", 93.0), ("2024-07-19", 184.0)]:
        tau = dte / 365.0
        for strike in [90.0, 95.0, 100.0, 105.0, 110.0]:
            opt_type = "P" if strike < S0 else "C"
            mid = max(2.50, abs(strike - S0) * 0.25 + 2.0 * np.sqrt(tau))
            rows.append(
                {
                    "quote_date": "2024-01-17",
                    "expire_date": exp_date,
                    "contractID": f"SPY_{exp_date}_{opt_type}_{int(strike)}",
                    "dte": dte,
                    "tau": tau,
                    "strike": strike,
                    "option_type": opt_type,
                    "bid": mid - 0.05,
                    "ask": mid + 0.05,
                    "mid": mid,
                    "spread": 0.10,
                    "last": mid,
                    "volume": 25,
                    "open_interest": 100,
                    "implied_volatility": 0.20,
                    "delta": 0.50 if opt_type == "C" else -0.35,
                    "gamma": 0.02,
                    "theta": -0.05,
                    "vega": 0.15,
                    "rho": 0.04,
                    "spot": S0,
                    "moneyness": strike / S0,
                    "rate": 0.04,
                    "div_yield": 0.015,
                }
            )
    # Inject bad quotes to verify filter rules
    bad_rows = [
        {**rows[0], "bid": 0.0, "ask": 0.10, "mid": 0.05},  # F1 zero bid
        {**rows[1], "bid": 3.0, "ask": 2.9, "mid": 2.95, "spread": -0.1},  # F2 crossed
        {**rows[2], "bid": 0.04, "ask": 0.06, "mid": 0.05, "spread": 0.02},  # F3 < $0.10
        {**rows[3], "dte": 4.0, "tau": 4.0 / 365.0},  # F5 short dte
        {**rows[4], "volume": 0, "open_interest": 0},  # F10 zero liquidity
    ]
    return pd.DataFrame(rows + bad_rows)


def test_bcc97_filter_pipeline_and_attrition() -> None:
    df_raw = _build_mock_option_chain()
    cfg = FilterConfig()
    df_clean, res = apply_filter_pipeline(df_raw, cfg)

    assert res.n_raw == len(df_raw)
    assert res.n_removed_zero_bid >= 1
    assert res.n_removed_crossed >= 1
    assert res.n_removed_min_price >= 1
    assert res.n_removed_short_maturity >= 1
    assert res.n_removed_vol_oi >= 1
    assert res.surface_adequate is False or len(df_clean) >= 15  # 15 contracts < min_total_contracts=20
    attrition = build_attrition_table([res])
    assert attrition.loc[0, "filter"] == "Raw"
    assert attrition.loc[len(attrition) - 1, "filter"] == "Final clean"


def test_crr_deamericanization_parity_and_no_put_skip() -> None:
    S = np.full(5, 100.0)
    K = np.array([85.0, 95.0, 110.0, 100.0, 115.0])  # includes ITM put K=110 > S=100
    tau = np.full(5, 0.5)
    r = np.full(5, 0.04)
    q = np.full(5, 0.015)
    sigma = np.full(5, 0.25)
    is_call = np.array([False, False, False, True, True])

    eep_numba = compute_eep_array_numba(S, K, tau, r, q, sigma, is_call, n_steps=200)
    eep_py = np.array([compute_eep(S[i], K[i], tau[i], r[i], q[i], sigma[i], bool(is_call[i]), 200) for i in range(5)])

    assert np.max(np.abs(eep_numba - eep_py)) < 1e-12
    assert eep_numba[2] > 0.05  # ITM put carries strictly positive early-exercise premium

    df = pd.DataFrame(
        {
            "spot": S,
            "strike": K,
            "tau": tau,
            "rate": r,
            "div_yield": q,
            "implied_volatility": sigma,
            "option_type": np.where(is_call, "C", "P"),
            "mid": np.array([1.2, 4.1, 13.5, 7.2, 2.3]),
            "moneyness": K / S,
        }
    )
    out = deamericanize_daily_vectorized(df, n_steps=200)
    assert np.max(np.abs(out["eep"].to_numpy() - eep_numba)) < 1e-12


def test_pcp_implied_dividend_recovery() -> None:
    S0, K, T, r, q_true = 100.0, 100.0, 0.5, 0.03, 0.018
    sigma = 0.22
    c_mid = bs_price_scalar(S0, K, T, r, q_true, sigma, True)
    p_mid = bs_price_scalar(S0, K, T, r, q_true, sigma, False)

    df_day = pd.DataFrame(
        [
            {"spot": S0, "div_yield": q_true, "tau": T, "strike": K, "option_type": "C", "mid": c_mid, "rate": r},
            {"spot": S0, "div_yield": q_true, "tau": T, "strike": K, "option_type": "P", "mid": p_mid, "rate": r},
        ]
    )
    res = pcp_implied_dividend(df_day)
    assert res["n_maturities_matched"] == 1
    assert abs(res["mean_implied_q"] - q_true) < 1e-6


def test_bs_iv_inversion_round_trip() -> None:
    S0, tau, r, q = 100.0, 0.5, 0.03, 0.015
    K = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    is_call = np.array([False, False, True, True, True])
    true_vols = np.array([0.28, 0.24, 0.21, 0.19, 0.18])
    prices = np.array([bs_price_scalar(S0, K[i], tau, r, q, true_vols[i], bool(is_call[i])) for i in range(5)])

    recovered_vols = bs_iv_array(prices, S0, K, np.full(5, tau), np.full(5, r), np.full(5, q), is_call)
    assert np.max(np.abs(recovered_vols - true_vols)) < 1e-7
