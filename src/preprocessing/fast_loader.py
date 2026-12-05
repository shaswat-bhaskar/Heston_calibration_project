"""
Vectorized High-Speed SPY Option JSON Loader (2014-2025).

Preserves the exact canonical schema and enrichment logic of SPYOptionLoader
(with optional contractID preservation for matched-contract OOS tracking),
replacing 21M per-row pd.Timestamp() calls with vectorized date mapping and
bulk DataFrame creation for a >30x parsing speedup.
"""

import os
import json
from typing import Dict, Optional, List
import numpy as np
import pandas as pd


class FastSPYOptionLoader:
    def __init__(
        self,
        json_dir: str,
        external_dir: str,
        default_rate: float = 0.02,
        default_div_yield: float = 0.015,
    ):
        self.json_dir = json_dir
        self.external_dir = external_dir
        self.default_rate = default_rate
        self.default_div_yield = default_div_yield

        self._spy_map: Dict[str, float] = {}
        self._vix_map: Dict[str, float] = {}
        self._div_map: Dict[str, float] = {}
        self._tr_map: Dict[str, tuple] = {}
        self._load_external_data(external_dir)

    def _load_external_data(self, ext_dir: str):
        spy_path = os.path.join(ext_dir, "spy_daily.parquet")
        if os.path.exists(spy_path):
            df = pd.read_parquet(spy_path)
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            self._spy_map = dict(zip(dates, df["spy_close"].astype(float)))

        vix_path = os.path.join(ext_dir, "vix_daily.parquet")
        if os.path.exists(vix_path):
            df = pd.read_parquet(vix_path)
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            self._vix_map = dict(zip(dates, df["vix_close"].astype(float)))

        div_path = os.path.join(ext_dir, "spy_div_yield.parquet")
        if os.path.exists(div_path):
            df = pd.read_parquet(div_path)
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            self._div_map = dict(zip(dates, df["div_yield"].astype(float)))

        tr_path = os.path.join(ext_dir, "treasury_yields.parquet")
        if os.path.exists(tr_path):
            df = pd.read_parquet(tr_path)
            df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            for d_str, grp in df.groupby("date_str", sort=False):
                mats = grp["maturity_years"].values.astype(np.float64)
                ylds = grp["yield_pct"].values.astype(np.float64)
                valid = np.isfinite(ylds)
                if valid.sum() >= 2:
                    m_v = mats[valid]
                    y_v = ylds[valid]
                    idx = np.argsort(m_v)
                    self._tr_map[d_str] = (m_v[idx], y_v[idx])

    def _get_json_path(self, year: int) -> str:
        suffix = str(year)[2:]
        return os.path.join(self.json_dir, f"spy_options_data_{suffix}.json")

    def _records_to_df(self, records: list, quote_date: str) -> pd.DataFrame:
        if not records:
            return pd.DataFrame()

        df_raw = pd.DataFrame.from_records(records)

        # Normalize option type
        raw_t = df_raw["type"].astype(str).str.strip().str.upper()
        is_c = raw_t.str.startswith("C")
        is_p = raw_t.str.startswith("P")
        valid_t = is_c | is_p
        if not valid_t.all():
            df_raw = df_raw[valid_t].copy()
            is_c = is_c[valid_t]
        opt_type = np.where(is_c, "C", "P")

        # Vectorized numeric conversions
        def to_flt(col):
            if col not in df_raw.columns:
                return np.full(len(df_raw), np.nan, dtype=np.float64)
            arr = pd.to_numeric(df_raw[col], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(arr), arr, np.nan)

        def to_int(col):
            if col not in df_raw.columns:
                return np.zeros(len(df_raw), dtype=np.int64)
            arr = pd.to_numeric(df_raw[col], errors="coerce").fillna(0).to_numpy()
            return arr.astype(np.int64)

        bid = to_flt("bid")
        ask = to_flt("ask")
        mark = to_flt("mark")

        valid_ba = np.isfinite(bid) & np.isfinite(ask) & (bid >= 0) & (ask >= 0)
        valid_m = np.isfinite(mark) & (mark >= 0)
        mid = np.where(valid_ba, 0.5 * (bid + ask), np.where(valid_m, mark, np.nan))
        spread = np.where(np.isfinite(bid) & np.isfinite(ask), ask - bid, np.nan)

        # Vectorized DTE computation via unique expiration strings
        exp_series = df_raw["expiration"].astype(str)
        uniq_exp = exp_series.unique()
        d_q = pd.Timestamp(quote_date)
        exp_ts = pd.to_datetime(uniq_exp, errors="coerce")
        dte_map = {}
        for s_val, ts_val in zip(uniq_exp, exp_ts):
            if pd.notna(ts_val):
                dte_map[s_val] = float((ts_val - d_q).days)
            else:
                dte_map[s_val] = np.nan
        dte = exp_series.map(dte_map).to_numpy(dtype=np.float64)
        tau = np.where(np.isfinite(dte) & (dte > 0), dte / 365.0, np.nan)

        strike = to_flt("strike")
        delta = to_flt("delta")

        # Spot
        spot = self._spy_map.get(quote_date, np.nan)
        if np.isnan(spot):
            c_mask = (opt_type == "C") & (dte >= 14) & (dte <= 60) & np.isfinite(delta)
            if np.any(c_mask):
                c_strikes = strike[c_mask]
                c_deltas = delta[c_mask]
                spot = float(c_strikes[np.argmin(np.abs(c_deltas - 0.50))])
            else:
                spot = float(np.nanmedian(strike))

        moneyness = strike / spot
        div_yield = self._div_map.get(quote_date, self.default_div_yield)

        rates = np.full(len(df_raw), self.default_rate, dtype=np.float64)
        if quote_date in self._tr_map:
            mats, ylds = self._tr_map[quote_date]
            valid_tau = np.isfinite(tau) & (tau > 0)
            rates[valid_tau] = np.interp(tau[valid_tau], mats, ylds) / 100.0

        contract_id = (
            df_raw["contractID"].astype(str).to_numpy()
            if "contractID" in df_raw.columns
            else np.array([""] * len(df_raw))
        )

        out = pd.DataFrame({
            "quote_date": quote_date,
            "expire_date": exp_series.to_numpy(),
            "contractID": contract_id,
            "dte": dte,
            "tau": tau,
            "strike": strike,
            "option_type": opt_type,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread": spread,
            "last": to_flt("last"),
            "volume": to_int("volume"),
            "open_interest": to_int("open_interest"),
            "implied_volatility": to_flt("implied_volatility"),
            "delta": delta,
            "gamma": to_flt("gamma"),
            "theta": to_flt("theta"),
            "vega": to_flt("vega"),
            "rho": to_flt("rho"),
            "spot": spot,
            "moneyness": moneyness,
            "rate": rates,
            "div_yield": div_yield,
        })
        return out

    def load_year_days(self, year: int, max_days: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        filepath = self._get_json_path(year)
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)

        daily_dfs = {}
        count = 0
        if isinstance(raw, dict):
            for date_str in sorted(raw.keys()):
                if max_days is not None and count >= max_days:
                    break
                recs = raw[date_str]
                if recs:
                    daily_dfs[date_str] = self._records_to_df(recs, date_str)
                    count += 1
        elif isinstance(raw, list):
            for day_list in raw:
                if max_days is not None and count >= max_days:
                    break
                if day_list and len(day_list) > 0:
                    date_str = str(day_list[0].get("date", f"{year}-unknown"))
                    daily_dfs[date_str] = self._records_to_df(day_list, date_str)
                    count += 1
        return daily_dfs
