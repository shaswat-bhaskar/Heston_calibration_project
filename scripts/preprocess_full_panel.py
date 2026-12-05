"""
Stage A: Full 12-Year Historical Data Preprocessing, Exact CRR De-Americanization,
European IV Computation, Caching to Annual Parquet, and Full Date-Level Eligibility Audit.

Processes 2014-2025 once from raw JSON files using FastSPYOptionLoader + Numba CRR (200 steps,
no skip heuristic) and caches cleaned daily surfaces in:
  results/final_research/checkpoints/processed_surfaces/processed_YYYY.parquet

Outputs full audit tables:
  results/final_research/data_eligibility_audit.csv  (every date across 2014-2025 SPY calendar + JSONs)
  results/final_research/tables/table05_historical_attrition.csv
"""
import os
import sys
import time
import json
import gc
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.fast_loader import FastSPYOptionLoader
from src.preprocessing.filters import apply_filter_pipeline, FilterConfig
from src.calibration.fast_engine import compute_eep_array_numba, bs_iv_array

JSON_DIR = os.path.join(PROJECT_ROOT, "data", "raw_10yr_json", "spy_options")
EXT_DIR = os.path.join(PROJECT_ROOT, "data", "external_clean")
CACHE_DIR = os.path.join(PROJECT_ROOT, "results", "final_research", "checkpoints", "processed_surfaces")
OUT_BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
OUT_TBL = os.path.join(OUT_BASE, "tables")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_TBL, exist_ok=True)


def run_preprocessing():
    t_master = time.time()
    loader = FastSPYOptionLoader(JSON_DIR, EXT_DIR)
    cfg = FilterConfig()

    # Load full 2014-2025 SPY trading calendar (including 2025-12-31)
    spy_df = pd.read_parquet(os.path.join(EXT_DIR, "spy_daily.parquet"))
    spy_df["date_str"] = pd.to_datetime(spy_df["date"]).dt.strftime("%Y-%m-%d")
    spy_dates_2014_2025 = sorted(spy_df[spy_df["date_str"] >= "2014-01-01"]["date_str"].unique())
    spy_set = set(spy_dates_2014_2025)

    all_filter_results = []
    date_audit_rows = []
    json_dates_seen = set()

    # Warm up Numba JIT on tiny dummy arrays
    _ = compute_eep_array_numba(
        np.array([100.0]), np.array([100.0]), np.array([0.25]),
        np.array([0.02]), np.array([0.015]), np.array([0.20]),
        np.array([True]), 200
    )
    _ = bs_iv_array(
        np.array([4.0]), 100.0, np.array([100.0]), np.array([0.25]),
        np.array([0.02]), np.array([0.015]), np.array([True])
    )

    for year in range(2014, 2026):
        t_yr = time.time()
        out_parquet = os.path.join(CACHE_DIR, f"processed_{year}.parquet")
        daily_dfs = loader.load_year_days(year)
        year_clean_frames = []
        n_adequate = 0
        n_inadequate = 0
        n_clamped_total = 0

        for date_str in sorted(daily_dfs.keys()):
            json_dates_seen.add(date_str)
            df_raw = daily_dfs[date_str]
            df_f, fres = apply_filter_pipeline(df_raw, cfg)
            all_filter_results.append(fres)

            spot_val = float(df_raw["spot"].iloc[0]) if len(df_raw) > 0 else np.nan
            in_spy_cal = date_str in spy_set

            audit_rec = fres.to_dict()
            audit_rec["year"] = year
            audit_rec["in_spy_calendar"] = in_spy_cal
            audit_rec["in_raw_json"] = True
            audit_rec["spot"] = spot_val

            if fres.surface_adequate and len(df_f) >= cfg.min_total_contracts:
                S_arr = df_f["spot"].to_numpy(dtype=np.float64)
                K_arr = df_f["strike"].to_numpy(dtype=np.float64)
                tau_arr = df_f["tau"].to_numpy(dtype=np.float64)
                r_arr = df_f["rate"].to_numpy(dtype=np.float64)
                q_arr = df_f["div_yield"].to_numpy(dtype=np.float64)
                prov_iv = df_f["implied_volatility"].to_numpy(dtype=np.float64)
                # Fallback if any surviving option has invalid provider IV
                bad_prov = ~np.isfinite(prov_iv) | (prov_iv <= 0.0)
                if np.any(bad_prov):
                    mid_tmp = df_f["mid"].to_numpy(dtype=np.float64)
                    is_c_tmp = (df_f["option_type"] == "C").to_numpy()
                    rec_iv = bs_iv_array(mid_tmp, float(S_arr[0]), K_arr, tau_arr, r_arr, q_arr, is_c_tmp)
                    prov_iv = np.where(bad_prov, np.where(np.isfinite(rec_iv), rec_iv, 0.20), prov_iv)

                is_c_arr = (df_f["option_type"] == "C").to_numpy()
                eeps = compute_eep_array_numba(S_arr, K_arr, tau_arr, r_arr, q_arr, prov_iv, is_c_arr, n_steps=200)

                mid_am = df_f["mid"].to_numpy(dtype=np.float64)
                bid_am = df_f["bid"].to_numpy(dtype=np.float64)
                ask_am = df_f["ask"].to_numpy(dtype=np.float64)

                raw_mid_eu = mid_am - eeps
                clamped_mask = raw_mid_eu <= 1e-6
                n_clamped = int(np.sum(clamped_mask))
                n_clamped_total += n_clamped

                mid_eu = np.maximum(raw_mid_eu, 1e-6)
                bid_eu = np.maximum(bid_am - eeps, 0.0)
                ask_eu = np.maximum(ask_am - eeps, 1e-6)

                # Compute consistent European BS implied volatility from mid_european
                iv_eu = bs_iv_array(mid_eu, float(S_arr[0]), K_arr, tau_arr, r_arr, q_arr, is_c_arr)

                df_f = df_f.copy()
                df_f["eep"] = eeps
                df_f["mid_european"] = mid_eu
                df_f["bid_european"] = bid_eu
                df_f["ask_european"] = ask_eu
                df_f["eep_pct"] = 100.0 * eeps / np.maximum(mid_am, 1e-8)
                df_f["iv_european"] = iv_eu

                # Keep clean valid European prices
                df_clean = df_f[df_f["mid_european"].notna() & (df_f["mid_european"] > 0)].copy()
                if len(df_clean) >= cfg.min_total_contracts:
                    year_clean_frames.append(df_clean)
                    n_adequate += 1
                    audit_rec["eligible"] = True
                    audit_rec["exclusion_reason"] = ""
                    audit_rec["n_deam_clamped"] = n_clamped
                    audit_rec["mean_eep"] = float(np.mean(eeps))
                    audit_rec["n_valid_iv_eu"] = int(np.sum(np.isfinite(iv_eu)))
                else:
                    n_inadequate += 1
                    audit_rec["eligible"] = False
                    audit_rec["exclusion_reason"] = "insufficient_valid_deam_contracts"
                    audit_rec["n_deam_clamped"] = n_clamped
                    audit_rec["mean_eep"] = float(np.mean(eeps))
                    audit_rec["n_valid_iv_eu"] = int(np.sum(np.isfinite(iv_eu)))
            else:
                n_inadequate += 1
                audit_rec["eligible"] = False
                audit_rec["exclusion_reason"] = (
                    f"inadequate_surface(n={fres.n_final},mat={fres.n_maturities})"
                )
                audit_rec["n_deam_clamped"] = 0
                audit_rec["mean_eep"] = np.nan
                audit_rec["n_valid_iv_eu"] = 0

            date_audit_rows.append(audit_rec)

        if year_clean_frames:
            df_year = pd.concat(year_clean_frames, ignore_index=True)
            df_year.to_parquet(out_parquet, index=False)
            n_rows_yr = len(df_year)
            del df_year
        else:
            n_rows_yr = 0

        del daily_dfs, year_clean_frames
        gc.collect()

        print(f"[{year}] {n_adequate} eligible / {n_adequate + n_inadequate} days | "
              f"{n_rows_yr:,} clean contracts | clamped={n_clamped_total} | {time.time()-t_yr:.1f}s", flush=True)

    # Add missing SPY trading days (present in SPY calendar 2014-2025, absent from raw JSON)
    missing_spy_dates = sorted(spy_set - json_dates_seen)
    for d_miss in missing_spy_dates:
        date_audit_rows.append({
            "date": d_miss,
            "year": int(d_miss[:4]),
            "in_spy_calendar": True,
            "in_raw_json": False,
            "n_raw": 0,
            "n_final": 0,
            "surface_adequate": False,
            "eligible": False,
            "exclusion_reason": "missing_from_raw_json",
            "spot": loader._spy_map.get(d_miss, np.nan),
        })

    df_audit = pd.DataFrame(date_audit_rows).sort_values("date").reset_index(drop=True)
    audit_path = os.path.join(OUT_BASE, "data_eligibility_audit.csv")
    df_audit.to_csv(audit_path, index=False)

    # Build complete 12-year attrition table
    from src.preprocessing.filters import build_attrition_table
    attrition_df = build_attrition_table(all_filter_results)
    attrition_df.to_csv(os.path.join(OUT_TBL, "table05_historical_attrition.csv"), index=False)

    n_elig = int(df_audit["eligible"].sum())
    n_json = int(df_audit["in_raw_json"].sum())
    n_tot_clean = int(df_audit.loc[df_audit["eligible"], "n_final"].sum())
    print("\n" + "=" * 75)
    print(f"PREPROCESSING COMPLETE in {time.time()-t_master:.1f}s")
    print(f"  SPY trading days (2014-2025): {len(spy_dates_2014_2025)}")
    print(f"  Days in raw JSONs:            {n_json}")
    print(f"  Missing from raw JSONs:       {len(missing_spy_dates)}")
    print(f"  Eligible calibration days:    {n_elig}")
    print(f"  Total clean eligible quotes:  {n_tot_clean:,}")
    print(f"  Saved audit:                  {audit_path}")
    print("=" * 75)


if __name__ == "__main__":
    run_preprocessing()
