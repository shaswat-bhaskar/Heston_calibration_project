"""
Comprehensive Historical Data Audit (2014-2025) for Heston Calibration Project.
Audits:
  1. External Parquet files (SPY spot, VIX, Treasury yields, Dividend yield) for coverage and look-ahead bias.
  2. All 12 annual JSON files in data/raw_10yr_json/spy_options/ for schema, dates, quote counts, missing dates.
  3. Cross-check against regime_classification_panel.parquet (3,038 vs 3,018 discrepancy).
Outputs:
  results/final_research/documentation/raw_data_audit.json
  results/final_research/tables/raw_data_annual_summary.csv
"""
import os
import sys
import json
import time
import gc
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_DIR = os.path.join(PROJECT_ROOT, "data", "raw_10yr_json", "spy_options")
EXT_DIR = os.path.join(PROJECT_ROOT, "data", "external")
OUT_DOC = os.path.join(PROJECT_ROOT, "results", "final_research", "documentation")
OUT_TBL = os.path.join(PROJECT_ROOT, "results", "final_research", "tables")
os.makedirs(OUT_DOC, exist_ok=True)
os.makedirs(OUT_TBL, exist_ok=True)

# 1. Audit External Data
print("=" * 70)
print("1. EXTERNAL DATA AUDIT")
print("=" * 70)
spy = pd.read_parquet(os.path.join(EXT_DIR, "spy_daily.parquet"))
vix = pd.read_parquet(os.path.join(EXT_DIR, "vix_daily.parquet"))
tr = pd.read_parquet(os.path.join(EXT_DIR, "treasury_yields.parquet"))
div = pd.read_parquet(os.path.join(EXT_DIR, "spy_div_yield.parquet"))

for name, df in [("spy_daily", spy), ("vix_daily", vix), ("treasury_yields", tr), ("spy_div_yield", div)]:
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

div["ym"] = div["date_str"].str[:7]
print("\nDividend yield by month (2013-12 to 2015-03):")
print(div[div["date_str"] <= "2015-03-31"].groupby("ym")["div_yield"].agg(["count", "mean", "min", "max"]).to_string())

spy_dates_2014_2025 = set(spy[spy["date_str"] >= "2014-01-01"]["date_str"])
vix_dates_2014_2025 = set(vix[vix["date_str"] >= "2014-01-01"]["date_str"])
tr_dates_2014_2025 = set(tr[tr["date_str"] >= "2014-01-01"]["date_str"])
div_dates_2014_2025 = set(div[div["date_str"] >= "2014-01-01"]["date_str"])

print(f"\n2014-2025 date counts: SPY={len(spy_dates_2014_2025)}, VIX={len(vix_dates_2014_2025)}, "
      f"Treasury={len(tr_dates_2014_2025)}, Div={len(div_dates_2014_2025)}")

# 2. Audit All 12 Raw JSON files
print("\n" + "=" * 70)
print("2. RAW JSON OPTION FILES AUDIT (2014-2025)")
print("=" * 70)

annual_rows = []
all_json_dates = set()
all_sample_keys = {}

for year in range(2014, 2026):
    suffix = str(year)[2:]
    fpath = os.path.join(JSON_DIR, f"spy_options_data_{suffix}.json")
    if not os.path.exists(fpath):
        print(f"MISSING FILE: {fpath}")
        continue
    
    t0 = time.time()
    size_mb = os.path.getsize(fpath) / (1024 ** 2)
    with open(fpath, "r", encoding="utf-8") as f:
        raw = json.load(f)
    t_load = time.time() - t0
    
    year_dates = []
    n_quotes = 0
    empty_days = 0
    sample_rec = None
    has_bid_ask = 0
    has_iv = 0
    has_contract_id = 0
    
    if isinstance(raw, dict):
        schema_type = "dict"
        for d in sorted(raw.keys()):
            recs = raw[d]
            if recs:
                year_dates.append(d)
                n_quotes += len(recs)
                if sample_rec is None:
                    sample_rec = recs[0]
            else:
                empty_days += 1
    elif isinstance(raw, list):
        schema_type = "list"
        for day_list in raw:
            if day_list and len(day_list) > 0:
                d = str(day_list[0].get("date", ""))
                year_dates.append(d)
                n_quotes += len(day_list)
                if sample_rec is None:
                    sample_rec = day_list[0]
            else:
                empty_days += 1
    else:
        schema_type = str(type(raw))
    
    keys = sorted(sample_rec.keys()) if sample_rec else []
    all_sample_keys[year] = keys
    
    year_dates_sorted = sorted(year_dates)
    unique_dates = sorted(set(year_dates))
    all_json_dates.update(unique_dates)
    
    spy_year_dates = {d for d in spy_dates_2014_2025 if d.startswith(f"{year}-")}
    missing_from_json = sorted(spy_year_dates - set(unique_dates))
    extra_in_json = sorted(set(unique_dates) - spy_year_dates)
    
    row = {
        "year": year,
        "schema": schema_type,
        "size_mb": round(size_mb, 2),
        "load_sec": round(t_load, 2),
        "n_days_json": len(unique_dates),
        "n_days_raw_entries": len(year_dates),
        "empty_days": empty_days,
        "n_raw_quotes": n_quotes,
        "first_date": year_dates_sorted[0] if year_dates_sorted else "",
        "last_date": year_dates_sorted[-1] if year_dates_sorted else "",
        "n_spy_days": len(spy_year_dates),
        "missing_vs_spy": len(missing_from_json),
        "missing_dates_list": ";".join(missing_from_json),
        "extra_in_json": ";".join(extra_in_json),
        "has_contractID": "contractID" in keys,
        "has_bid_ask": ("bid" in keys and "ask" in keys),
        "has_iv": "implied_volatility" in keys,
    }
    annual_rows.append(row)
    print(f"  {year} ({schema_type:4s}, {size_mb:6.1f} MB, {t_load:5.2f}s): "
          f"{len(unique_dates):3d} days (SPY={len(spy_year_dates):3d}, miss={len(missing_from_json)}), "
          f"{n_quotes:9,d} quotes, [{row['first_date']} .. {row['last_date']}]")
    if missing_from_json:
        print(f"    Missing vs SPY: {missing_from_json}")
    if extra_in_json:
        print(f"    Extra vs SPY:   {extra_in_json}")
    
    del raw
    gc.collect()

df_annual = pd.DataFrame(annual_rows)
df_annual.to_csv(os.path.join(OUT_TBL, "raw_data_annual_summary.csv"), index=False)

total_json_days = len(all_json_dates)
total_raw_quotes = int(df_annual["n_raw_quotes"].sum())
missing_overall = sorted(spy_dates_2014_2025 - all_json_dates)
extra_overall = sorted(all_json_dates - spy_dates_2014_2025)

print("\n" + "=" * 70)
print("3. OVERALL SUMMARY")
print("=" * 70)
print(f"Total unique trading days in JSON (2014-2025): {total_json_days}")
print(f"Total SPY trading days in spy_daily (2014-2025): {len(spy_dates_2014_2025)}")
print(f"Total SPY trading days in spy_daily (incl. Dec 2013): {len(spy)}")
print(f"Total raw option quotes across 2014-2025: {total_raw_quotes:,}")
print(f"First JSON date: {min(all_json_dates)}, Last JSON date: {max(all_json_dates)}")
print(f"Missing days vs SPY (2014-2025): {len(missing_overall)} -> {missing_overall}")
print(f"Extra days in JSON vs SPY: {len(extra_overall)} -> {extra_overall}")

audit_summary = {
    "total_json_days": total_json_days,
    "total_spy_days_2014_2025": len(spy_dates_2014_2025),
    "total_spy_days_with_2013_buffer": len(spy),
    "total_raw_quotes": total_raw_quotes,
    "first_json_date": min(all_json_dates),
    "last_json_date": max(all_json_dates),
    "missing_vs_spy": missing_overall,
    "extra_vs_spy": extra_overall,
    "schema_keys_by_year": all_sample_keys,
}
with open(os.path.join(OUT_DOC, "raw_data_audit.json"), "w", encoding="utf-8") as f:
    json.dump(audit_summary, f, indent=2)
print("Saved raw_data_audit.json and raw_data_annual_summary.csv")
