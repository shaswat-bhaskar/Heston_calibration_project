"""
Builds clean, strictly causal external data in data/external_clean/ (SPY spot, VIX,
trailing 252-day SPY dividend yield without look-ahead backfilling, and US Treasury yields).
Uses start='2012-12-01' so the rolling 252-day dividend yield is populated on 2014-01-02
without backfilling, and end='2026-01-01' (exclusive) to capture full 2025 coverage.
"""
import os
import pandas as pd
import numpy as np
import yfinance as yf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CLEAN_EXT = os.path.join(PROJECT_ROOT, "data", "external_clean")
os.makedirs(CLEAN_EXT, exist_ok=True)

START_FETCH = "2012-12-01"
END_FETCH = "2026-01-01"

print("Fetching SPY (unadjusted close) 2012-12-01..2025-12-31...")
spy = yf.download("SPY", start=START_FETCH, end=END_FETCH, progress=False, auto_adjust=False)
if isinstance(spy.columns, pd.MultiIndex):
    spy.columns = spy.columns.get_level_values(0)
spy_df = pd.DataFrame({
    "date": pd.to_datetime(spy.index).date,
    "spy_close": spy["Close"].values.astype(float),
    "spy_adj_close": spy["Adj Close"].values.astype(float),
})
spy_df = spy_df.sort_values("date").reset_index(drop=True)

print("Fetching VIX 2012-12-01..2025-12-31...")
vix = yf.download("^VIX", start=START_FETCH, end=END_FETCH, progress=False)
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)
vix_df = pd.DataFrame({
    "date": pd.to_datetime(vix.index).date,
    "vix_close": vix["Close"].values.astype(float),
})
vix_df = vix_df.sort_values("date").reset_index(drop=True)

print("Fetching SPY dividends (causal trailing 12M yield, zero bfill)...")
divs = yf.Ticker("SPY").dividends.reset_index()
divs.columns = ["date", "dividend"]
divs["date"] = pd.to_datetime(divs["date"]).dt.date
divs_agg = divs.groupby("date", as_index=False)["dividend"].sum()

div_ts = spy_df[["date", "spy_close"]].merge(divs_agg, on="date", how="left")
div_ts["daily_div"] = div_ts["dividend"].fillna(0.0)
# Exact causal trailing 252 trading days (~1 calendar year) sum / current spot
div_ts["trailing_12m_div"] = div_ts["daily_div"].rolling(window=252, min_periods=252).sum()
div_ts["div_yield"] = (div_ts["trailing_12m_div"] / div_ts["spy_close"]).clip(0.005, 0.06)
# Forward-fill any missing, never backfill into 2014+
div_ts["div_yield"] = div_ts["div_yield"].ffill()

# Restrict output external files to 2013-12-02 .. 2025-12-31 (matching original buffer + full 2025)
cutoff_start = pd.Timestamp("2013-12-02").date()
spy_out = spy_df[spy_df["date"] >= cutoff_start].reset_index(drop=True)
vix_out = vix_df[vix_df["date"] >= cutoff_start].reset_index(drop=True)
div_out = div_ts[div_ts["date"] >= cutoff_start][["date", "div_yield"]].reset_index(drop=True)

# Verify no NaNs in 2014-2025
assert not div_out["div_yield"].isna().any(), "NaNs in div_yield!"

# Verify early 2014 causal div_yield and 2025-12-31 coverage
div_2014 = div_out[pd.to_datetime(div_out["date"]) >= "2014-01-01"].head(5)
print("Early 2014 causal div_yield:")
print(div_2014.to_string(index=False))
print(f"2025-12-31 SPY: {spy_out.tail(1).to_dict('records')}")
print(f"2025-12-31 VIX: {vix_out.tail(1).to_dict('records')}")

spy_out.to_parquet(os.path.join(CLEAN_EXT, "spy_daily.parquet"), index=False)
vix_out.to_parquet(os.path.join(CLEAN_EXT, "vix_daily.parquet"), index=False)
div_out.to_parquet(os.path.join(CLEAN_EXT, "spy_div_yield.parquet"), index=False)

# Retain existing treasury_yields.parquet or fetch via FRED if missing
tr_path = os.path.join(CLEAN_EXT, "treasury_yields.parquet")
if not os.path.exists(tr_path):
    try:
        from pandas_datareader import data as web
        fred_series = {"DGS1MO": 1/12, "DGS3MO": 3/12, "DGS6MO": 6/12, "DGS1": 1.0, "DGS2": 2.0, "DGS5": 5.0}
        frames = []
        for code, mat in fred_series.items():
            s = web.DataReader(code, "fred", START_FETCH, END_FETCH)
            df_t = pd.DataFrame({"date": pd.to_datetime(s.index).date, "maturity_years": mat, "yield_pct": s[code].values})
            frames.append(df_t)
        pd.concat(frames, ignore_index=True).ffill().to_parquet(tr_path, index=False)
    except Exception as exc:
        raise FileNotFoundError(f"Missing {tr_path} and FRED fetch failed: {exc}")
print("Saved clean external datasets to data/external_clean/")
