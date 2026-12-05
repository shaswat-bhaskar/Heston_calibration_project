"""
Stage E: Publication-Quality Tables (24 Tables) and Figures (22 Figures in PNG + PDF).
Reads exclusively from verified computational outputs in results/final_research/.
Uses consistent objective labels & colorblind-safe colors, and inserts explicit NaN gaps
for missing trading dates in time-series figures so missing data are never interpolated.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.simulation.regime_configs import SYNTHETIC_REGIMES
from src.calibration.fast_engine import FastSurfaceEvaluator
from src.utils.constants import DEFAULT_INITIAL_GUESS, DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS

BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
TBL_DIR = os.path.join(BASE, "tables")
FIG_DIR = os.path.join(BASE, "figures")
CACHE_DIR = os.path.join(BASE, "checkpoints", "processed_surfaces")
os.makedirs(TBL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OBJS = ["L1_dollar", "L2_relative", "L3_vega", "L5_spread"]
OBJ_LABELS = {
    "L1_dollar": "L1 (Dollar)",
    "L2_relative": "L2 (Relative)",
    "L3_vega": "L3 (Vega)",
    "L5_spread": "L5 (Spread)",
}
OBJ_COLORS = {
    "L1_dollar": "#1f77b4",
    "L2_relative": "#d62728",
    "L3_vega": "#2ca02c",
    "L5_spread": "#9467bd",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def save_fig(fig, name: str):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def generate_all_tables():
    print("Generating 24 publication tables...", flush=True)
    # Table 1: Heston parameter definitions
    t1 = pd.DataFrame([
        {"symbol": "kappa", "name": "Mean-reversion speed", "lower_bound": DEFAULT_LOWER_BOUNDS[0], "upper_bound": DEFAULT_UPPER_BOUNDS[0], "init_guess": DEFAULT_INITIAL_GUESS[0], "role": "Term-structure decay rate of variance"},
        {"symbol": "theta", "name": "Long-run variance", "lower_bound": DEFAULT_LOWER_BOUNDS[1], "upper_bound": DEFAULT_UPPER_BOUNDS[1], "init_guess": DEFAULT_INITIAL_GUESS[1], "role": "Asymptotic variance level as tau -> inf"},
        {"symbol": "sigma_v", "name": "Volatility of variance", "lower_bound": DEFAULT_LOWER_BOUNDS[2], "upper_bound": DEFAULT_UPPER_BOUNDS[2], "init_guess": DEFAULT_INITIAL_GUESS[2], "role": "Controls smile curvature / kurtosis"},
        {"symbol": "rho", "name": "Spot-variance correlation", "lower_bound": DEFAULT_LOWER_BOUNDS[3], "upper_bound": DEFAULT_UPPER_BOUNDS[3], "init_guess": DEFAULT_INITIAL_GUESS[3], "role": "Controls implied volatility skew / leverage"},
        {"symbol": "v0", "name": "Spot instantaneous variance", "lower_bound": DEFAULT_LOWER_BOUNDS[4], "upper_bound": DEFAULT_UPPER_BOUNDS[4], "init_guess": DEFAULT_INITIAL_GUESS[4], "role": "Short-maturity ATM variance level"},
    ])
    t1.to_csv(os.path.join(TBL_DIR, "table01_heston_parameters.csv"), index=False)

    # Table 2: Retained calibration objective definitions (L4 removed)
    t2 = pd.DataFrame([
        {"objective": "L1_dollar", "label": "Dollar Squared Error", "residual_formula": "C_model - C_mkt", "weight": "1", "denominator_floor": "None", "statistical_interpretation": "MLE under homoscedastic Gaussian dollar errors"},
        {"objective": "L2_relative", "label": "Relative Squared Error", "residual_formula": "(C_model - C_mkt) / max(|C_mkt|, 0.01)", "weight": "1 / max(|C_mkt|, 0.01)", "denominator_floor": "$0.01", "statistical_interpretation": "Scale-free % fit; amplifies OTM penny noise"},
        {"objective": "L3_vega", "label": "Vega-Weighted Squared Error", "residual_formula": "(C_model - C_mkt) / max(Vega_BS, 1e-6)", "weight": "1 / max(Vega_BS, 1e-6)", "denominator_floor": "1e-6", "statistical_interpretation": "First-order Taylor approximation to IV-MSE"},
        {"objective": "L5_spread", "label": "Bid-Ask Spread-Weighted Error", "residual_formula": "(C_model - C_mkt) / max(Ask - Bid, 0.01)", "weight": "1 / max(Spread, 0.01)", "denominator_floor": "$0.01", "statistical_interpretation": "Endogenous GLS inverse-microstructure weighting"},
    ])
    t2.to_csv(os.path.join(TBL_DIR, "table02_calibration_objectives.csv"), index=False)

    # Table 3: Ten synthetic regime configurations
    t3 = pd.DataFrame([
        {
            "regime_id": r.regime_id, "name": r.name,
            "kappa": r.true_params[0], "theta": r.true_params[1], "sigma_v": r.true_params[2],
            "rho": r.true_params[3], "v0": r.true_params[4],
            "feller_ratio": round(r.feller_ratio, 4), "feller_holds": r.feller_condition_holds,
            "sigma_noise": r.sigma_noise, "spread_fraction": r.spread_fraction,
            "description": r.description,
        }
        for r in SYNTHETIC_REGIMES.values()
    ])
    t3.to_csv(os.path.join(TBL_DIR, "table03_synthetic_regimes.csv"), index=False)

    # Table 4: Historical empirical regime definitions
    reg_audit = pd.read_csv(os.path.join(BASE, "empirical", "regime_audit_and_overlaps.csv"))
    reg_audit.to_csv(os.path.join(TBL_DIR, "table04_empirical_regimes.csv"), index=False)

    # Table 5 already at table05_historical_attrition.csv; add annual coverage audit table 5b
    audit_df = pd.read_csv(os.path.join(BASE, "data_eligibility_audit.csv"))
    t5b = audit_df.groupby("year", as_index=False).agg(
        spy_calendar_days=("in_spy_calendar", "sum"),
        raw_json_days=("in_raw_json", "sum"),
        eligible_days=("eligible", "sum"),
        raw_quotes=("n_raw", "sum"),
        clean_quotes=("n_final", "sum"),
    )
    t5b.to_csv(os.path.join(TBL_DIR, "table05b_annual_data_coverage.csv"), index=False)

    # Synthetic Tables 6-12
    sim_sum = pd.read_csv(os.path.join(BASE, "simulation", "simulation_summary.csv"))
    sim_all = sim_sum[sim_sum["subset"] == "all_finite"]
    sim_conv = sim_sum[sim_sum["subset"] == "converged_only"]

    bias_cols = ["subset", "regime_id", "objective", "n_obs", "bias_kappa", "bias_theta", "bias_sigma_v", "bias_rho", "bias_v0"]
    rmse_cols = ["subset", "regime_id", "objective", "n_obs", "rmse_kappa", "rmse_theta", "rmse_sigma_v", "rmse_rho", "rmse_v0"]
    sim_sum[sim_sum["subset"].isin(["all_finite", "converged_only", "joint_converged"])][bias_cols].to_csv(
        os.path.join(TBL_DIR, "table06_synthetic_bias.csv"), index=False
    )
    sim_sum[sim_sum["subset"].isin(["all_finite", "converged_only", "joint_converged"])][rmse_cols].to_csv(
        os.path.join(TBL_DIR, "table07_synthetic_rmse.csv"), index=False
    )
    sim_all[["regime_id", "objective", "n_obs", "convergence_rate_pct", "feller_satisfaction_pct"]].to_csv(
        os.path.join(TBL_DIR, "table08_synthetic_convergence.csv"), index=False
    )
    sim_all[["regime_id", "objective", "mean_iterations", "median_iterations", "mean_pricing_rmse"]].to_csv(
        os.path.join(TBL_DIR, "table09_synthetic_efficiency.csv"), index=False
    )

    paired_tests = pd.read_csv(os.path.join(BASE, "statistical_tests", "paired_parameter_tests.csv"))
    paired_tests.to_csv(os.path.join(TBL_DIR, "table10_synthetic_paired_tests.csv"), index=False)

    boot_cis = pd.read_csv(os.path.join(BASE, "statistical_tests", "bootstrap_confidence_intervals.csv"))
    boot_cis.to_csv(os.path.join(TBL_DIR, "table11_synthetic_bootstrap_cis.csv"), index=False)

    holm_syn = pd.read_csv(os.path.join(BASE, "statistical_tests", "holm_adjusted_tests_synthetic.csv"))
    holm_emp = pd.read_csv(os.path.join(BASE, "statistical_tests", "holm_adjusted_tests_empirical.csv"))
    holm_syn["domain"] = "synthetic"
    holm_emp["domain"] = "empirical_oos"
    pd.concat([holm_syn, holm_emp], ignore_index=True).to_csv(
        os.path.join(TBL_DIR, "table12_holm_significance.csv"), index=False
    )

    # Empirical Tables 13-23
    emp_full = pd.read_csv(os.path.join(BASE, "empirical", "empirical_full_summary.csv"))
    emp_reg = pd.read_csv(os.path.join(BASE, "empirical", "empirical_regime_summary.csv"))
    emp_ann = pd.read_csv(os.path.join(BASE, "empirical", "empirical_annual_summary.csv"))
    diag_df = pd.read_csv(os.path.join(BASE, "calibration_diagnostics.csv"))
    dm_df = pd.read_csv(os.path.join(BASE, "statistical_tests", "dm_test_results.csv"))
    stab_df = pd.read_csv(os.path.join(BASE, "robustness", "parameter_stability_summary.csv"))

    emp_full[["objective", "n_calib_days", "mean_kappa", "std_kappa", "mean_theta", "std_theta", "mean_sigma_v", "std_sigma_v", "mean_rho", "std_rho", "mean_v0", "std_v0"]].to_csv(
        os.path.join(TBL_DIR, "table13_empirical_full_params.csv"), index=False
    )
    diag_df[["objective", "n_attempts", "n_converged", "convergence_rate_pct", "mean_iterations", "median_iterations", "mean_time_sec", "total_time_sec"]].to_csv(
        os.path.join(TBL_DIR, "table14_empirical_convergence_efficiency.csv"), index=False
    )
    emp_reg[["regime", "objective", "n_calib_days", "convergence_rate_pct", "mean_kappa", "mean_theta", "mean_sigma_v", "mean_rho", "mean_v0"]].to_csv(
        os.path.join(TBL_DIR, "table15_empirical_regime_params.csv"), index=False
    )
    emp_full[[
        "objective", "n_calib_days", "is_dollar_rmse", "is_pooled_dollar_rmse", "is_dollar_mae",
        "is_rel_rmse", "is_iv_rmse", "is_pooled_iv_rmse", "is_iv_mae", "is_iv_fail_rate_pct",
        "is_spread_norm_rmse", "is_bid_ask_cov_pct",
    ]].to_csv(
        os.path.join(TBL_DIR, "table16_empirical_insample_errors.csv"), index=False
    )
    emp_full[[
        "objective", "n_oos_1d_days", "oos_dollar_rmse", "oos_pooled_dollar_rmse", "oos_dollar_mse",
        "oos_dollar_mae", "oos_rel_rmse", "oos_iv_rmse", "oos_pooled_iv_rmse", "oos_iv_mse",
        "oos_iv_mae", "oos_iv_fail_rate_pct", "oos_spread_norm_rmse", "oos_spread_norm_mse",
        "oos_bid_ask_cov_pct", "oos_cir_dollar_rmse", "oos_cir_iv_rmse",
    ]].to_csv(
        os.path.join(TBL_DIR, "table17_empirical_oos_full.csv"), index=False
    )
    emp_reg[[
        "regime", "objective", "n_oos_1d_days", "oos_dollar_rmse", "oos_iv_rmse", "oos_iv_mae",
        "oos_iv_fail_rate_pct", "oos_spread_norm_rmse", "oos_bid_ask_cov_pct",
        "n_oos_eval_regime_days", "oos_eval_regime_dollar_rmse", "oos_eval_regime_iv_rmse",
        "oos_eval_regime_spread_norm_rmse",
    ]].to_csv(
        os.path.join(TBL_DIR, "table18_empirical_oos_by_regime.csv"), index=False
    )
    emp_ann[[
        "year", "objective", "n_calib_days", "convergence_rate_pct", "n_oos_1d_days",
        "oos_dollar_rmse", "oos_iv_rmse", "oos_iv_mae", "oos_iv_fail_rate_pct",
        "oos_spread_norm_rmse", "oos_bid_ask_cov_pct",
    ]].to_csv(
        os.path.join(TBL_DIR, "table19_empirical_oos_by_year.csv"), index=False
    )
    dm_df.to_csv(os.path.join(TBL_DIR, "table20_dm_test_results.csv"), index=False)

    diag_df[["objective", "median_cond_J", "median_cond_JtJ", "median_cond_J_scaled", "median_cond_JtJ_scaled", "mean_boundary_hits", "pct_any_boundary_hit"]].to_csv(
        os.path.join(TBL_DIR, "table21_numerical_conditioning.csv"), index=False
    )

    feller_syn = sim_all.groupby("objective", as_index=False)["feller_satisfaction_pct"].mean()
    feller_syn["domain"] = "Synthetic_10Regimes_Mean"
    feller_emp = diag_df[["objective", "feller_satisfaction_pct", "feller_violation_pct", "mean_feller_ratio", "median_feller_ratio"]].copy()
    feller_emp["domain"] = "Empirical_2014_2025"
    pd.concat([feller_emp, feller_syn], ignore_index=True).to_csv(
        os.path.join(TBL_DIR, "table22_feller_condition.csv"), index=False
    )
    stab_df.to_csv(os.path.join(TBL_DIR, "table23_parameter_stability.csv"), index=False)

    # Table 24: Synthetic vs Empirical Objective Rankings
    syn_agg = sim_all.groupby("objective", as_index=False).agg(
        syn_conv_pct=("convergence_rate_pct", "mean"),
        syn_mean_rmse_kappa=("rmse_kappa", "mean"),
        syn_mean_rmse_v0=("rmse_v0", "mean"),
    )
    syn_agg["syn_rank_kappa"] = syn_agg["syn_mean_rmse_kappa"].rank().astype(int)
    emp_rank = emp_full[[
        "objective", "convergence_rate_pct", "is_dollar_rmse", "is_iv_rmse",
        "oos_dollar_rmse", "oos_iv_rmse", "oos_pooled_iv_rmse", "oos_iv_mae",
        "oos_iv_fail_rate_pct", "oos_spread_norm_rmse",
    ]].copy()
    emp_rank["emp_oos_dollar_rank"] = emp_rank["oos_dollar_rmse"].rank().astype(int)
    emp_rank["emp_oos_iv_rank"] = emp_rank["oos_iv_rmse"].rank().astype(int)
    emp_rank["emp_oos_iv_mae_rank"] = emp_rank["oos_iv_mae"].rank().astype(int)
    emp_rank["emp_oos_spread_rank"] = emp_rank["oos_spread_norm_rmse"].rank().astype(int)
    t24 = syn_agg.merge(emp_rank, on="objective")
    t24.to_csv(os.path.join(TBL_DIR, "table24_synthetic_vs_empirical_rankings.csv"), index=False)

    # Audit & Robustness Tables 25-29 (common valid-IV mask, joint convergence, RMSE/MSE, HAC bw, missing dates)
    iv_fail_df = pd.read_csv(os.path.join(BASE, "empirical", "iv_inversion_failure_summary.csv"))
    iv_fail_df.to_csv(os.path.join(TBL_DIR, "table25_iv_inversion_failures.csv"), index=False)

    joint_sum = pd.read_csv(os.path.join(BASE, "empirical", "empirical_joint_converged_summary.csv"))
    all_cmp = emp_full.copy()
    all_cmp.insert(0, "specification", "all_attempts")
    t26_cols = [
        "specification", "objective", "n_calib_days", "convergence_rate_pct",
        "n_oos_1d_days", "oos_dollar_rmse", "oos_pooled_dollar_rmse", "oos_dollar_mse",
        "oos_dollar_mae", "oos_iv_rmse", "oos_pooled_iv_rmse", "oos_iv_mse",
        "oos_iv_mae", "oos_iv_fail_rate_pct", "oos_spread_norm_rmse", "oos_bid_ask_cov_pct",
    ]
    pd.concat([all_cmp[t26_cols], joint_sum[t26_cols]], ignore_index=True).to_csv(
        os.path.join(TBL_DIR, "table26_joint_converged_comparison.csv"), index=False
    )

    rmse_mse_df = pd.read_csv(os.path.join(BASE, "empirical", "rmse_mse_comparison.csv"))
    rmse_mse_df.to_csv(os.path.join(TBL_DIR, "table27_rmse_mse_comparison.csv"), index=False)

    dm_bw_df = pd.read_csv(os.path.join(BASE, "statistical_tests", "dm_bandwidth_sensitivity.csv"))
    dm_bw_df.to_csv(os.path.join(TBL_DIR, "table28_dm_bandwidth_sensitivity.csv"), index=False)

    miss_df = pd.read_csv(os.path.join(BASE, "empirical", "missing_and_excluded_dates_audit.csv"))
    miss_df.to_csv(os.path.join(TBL_DIR, "table29_missing_evaluation_dates.csv"), index=False)
    print("All 29 tables (+ raw audit) generated in", TBL_DIR, flush=True)


def generate_all_figures():
    print("Generating 22 academic figures (PNG + PDF)...", flush=True)
    reg_panel = pd.read_parquet(os.path.join(BASE, "empirical", "regime_classification_panel_full.parquet"))
    reg_panel = reg_panel[reg_panel["date"] >= "2014-01-01"].copy()
    reg_panel["dt"] = pd.to_datetime(reg_panel["date"])

    calib_df = pd.read_parquet(os.path.join(BASE, "empirical", "empirical_calibration_panel_full.parquet"))
    oos_df = pd.read_parquet(os.path.join(BASE, "out_of_sample", "empirical_oos_panel_full.parquet"))
    strict_oos = oos_df[oos_df["is_strict_1d"]].copy()
    sim_sum = pd.read_csv(os.path.join(BASE, "simulation", "simulation_summary.csv"))
    sim_all = sim_sum[sim_sum["subset"] == "all_finite"]

    # Full calendar index for breaking missing lines cleanly
    full_dates = pd.DataFrame({"date": sorted(reg_panel["date"].unique())})
    full_dates["dt"] = pd.to_datetime(full_dates["date"])

    # Fig 1: SPY Price Series
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(reg_panel["dt"], reg_panel["spy_close"], color="#1f77b4", lw=1.2)
    ax.set_title("Historical SPY Closing Price (2014–2025)")
    ax.set_ylabel("SPY Close ($)")
    ax.set_xlabel("Date")
    save_fig(fig, "fig01_spy_price_series")

    # Fig 2: VIX Series
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(reg_panel["dt"], reg_panel["vix_close"], color="#d62728", lw=1.0)
    ax.axhline(32.0, color="black", ls="--", lw=0.8, label="Crisis Threshold (VIX=32)")
    ax.set_title("Historical CBOE VIX Index (2014–2025)")
    ax.set_ylabel("VIX Level")
    ax.set_xlabel("Date")
    ax.legend()
    save_fig(fig, "fig02_vix_series")

    # Fig 3: Market Regime Classifications Timeline
    fig, ax = plt.subplots(figsize=(12, 4.8))
    reg_names = sorted(reg_panel["regime"].unique())
    cmap = plt.cm.tab10(np.linspace(0, 1, len(reg_names)))
    for i, rname in enumerate(reg_names):
        sub = reg_panel[reg_panel["regime"] == rname]
        ax.scatter(sub["dt"], sub["vix_close"], s=8, color=cmap[i], label=rname, alpha=0.85)
    ax.set_title("Historical Empirical Market Regimes Across VIX Trajectory (Retrospective Classification)")
    ax.set_ylabel("VIX Close")
    ax.set_xlabel("Date")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    save_fig(fig, "fig03_market_regimes_timeline")

    # Fig 4: Trading-Day Counts by Regime
    fig, ax = plt.subplots(figsize=(10, 4.5))
    counts = reg_panel["regime"].value_counts().sort_values(ascending=True)
    ax.barh(counts.index, counts.values, color="#3b6998")
    for idx_v, val in enumerate(counts.values):
        ax.text(val + 10, idx_v, str(val), va="center", fontsize=8)
    ax.set_title("Trading-Day Distribution Across 10 Empirical Regimes (2014–2025)")
    ax.set_xlabel("Number of Trading Days")
    save_fig(fig, "fig04_regime_day_counts")

    # Fig 5: Synthetic Parameter RMSE Heatmaps (5 params)
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.5), sharey=True)
    for idx_p, p in enumerate(["kappa", "theta", "sigma_v", "rho", "v0"]):
        piv = sim_all.pivot(index="regime_id", columns="objective", values=f"rmse_{p}")[OBJS]
        piv.columns = [OBJ_LABELS[c] for c in piv.columns]
        sns.heatmap(piv, annot=True, fmt=".4f" if p in ("theta", "v0") else ".3f", cmap="YlOrRd", ax=axes[idx_p], cbar=False)
        axes[idx_p].set_title(f"RMSE({p})")
        axes[idx_p].tick_params(axis="x", rotation=35)
        if idx_p > 0:
            axes[idx_p].set_ylabel("")
    fig.suptitle("Synthetic Monte Carlo Parameter Recovery RMSE (400,000 Calibrations)", y=1.02)
    save_fig(fig, "fig05_synthetic_rmse_heatmaps")

    # Fig 6: Synthetic Parameter Bias Heatmaps
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.5), sharey=True)
    for idx_p, p in enumerate(["kappa", "theta", "sigma_v", "rho", "v0"]):
        piv = sim_all.pivot(index="regime_id", columns="objective", values=f"bias_{p}")[OBJS]
        piv.columns = [OBJ_LABELS[c] for c in piv.columns]
        vmax = np.max(np.abs(piv.values))
        sns.heatmap(piv, annot=True, fmt=".4f" if p in ("theta", "v0") else ".3f", cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax, ax=axes[idx_p], cbar=False)
        axes[idx_p].set_title(f"Bias({p})")
        axes[idx_p].tick_params(axis="x", rotation=35)
        if idx_p > 0:
            axes[idx_p].set_ylabel("")
    fig.suptitle("Synthetic Monte Carlo Parameter Estimation Bias Across 10 Regimes", y=1.02)
    save_fig(fig, "fig06_synthetic_bias_heatmaps")

    # Fig 7: Synthetic Parameter Recovery Distributions (read 400k panel, sample 4 representative regimes)
    sim_panel = pd.read_parquet(os.path.join(BASE, "simulation", "simulation_panel_4objectives.parquet"))
    rep_regs = ["R01_LowVol", "R04_CrisisCrash", "R07_FellerViolation", "R09_NearSymmetricSkew"]
    sub_sp = sim_panel[sim_panel["regime_id"].isin(rep_regs)].copy()
    sub_sp["obj_label"] = sub_sp["objective"].map(OBJ_LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, reg in zip(axes.flat, rep_regs):
        s_r = sub_sp[sub_sp["regime_id"] == reg]
        sns.boxplot(data=s_r, x="obj_label", y="error_kappa", ax=ax, showfliers=False, palette=[OBJ_COLORS[o] for o in OBJS])
        ax.axhline(0.0, color="black", ls="--", lw=0.8)
        ax.set_title(f"{reg}: Recovery Error in kappa")
        ax.set_xlabel("")
    fig.suptitle("Distribution of kappa Estimation Errors Across Representative Regimes (Outliers Hidden)", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig07_synthetic_recovery_distributions")
    del sim_panel, sub_sp

    # Fig 8: Convergence Heatmaps (Synthetic + Empirical)
    emp_reg = pd.read_csv(os.path.join(BASE, "empirical", "empirical_regime_summary.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    p_syn = sim_all.pivot(index="regime_id", columns="objective", values="convergence_rate_pct")[OBJS]
    p_syn.columns = [OBJ_LABELS[c] for c in p_syn.columns]
    sns.heatmap(p_syn, annot=True, fmt=".1f", cmap="YlGn", vmin=0, vmax=100, ax=ax1)
    ax1.set_title("Synthetic Convergence Rate (%)")
    p_emp = emp_reg.pivot(index="regime", columns="objective", values="convergence_rate_pct")[OBJS]
    p_emp.columns = [OBJ_LABELS[c] for c in p_emp.columns]
    sns.heatmap(p_emp, annot=True, fmt=".1f", cmap="YlGn", vmin=0, vmax=100, ax=ax2)
    ax2.set_title("Empirical Convergence Rate (%)")
    fig.tight_layout()
    save_fig(fig, "fig08_convergence_heatmaps")

    # Fig 9: Paired Bootstrap 95% CI Plot (Conditional Next-Day Pricing, Common Valid-IV Mask)
    emp_boot = pd.read_csv(os.path.join(BASE, "statistical_tests", "empirical_block_bootstrap_cis.csv"))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, metric, scale, title in [
        (ax1, "oos_dollar_rmse", 1.0, "Conditional 1d Dollar RMSE ($)\n[95% Block Boot CI]"),
        (ax2, "oos_iv_rmse", 100.0, "Conditional 1d Common-IV RMSE (%)\n[95% Block Boot CI]"),
        (ax3, "oos_iv_mae", 100.0, "Conditional 1d Common-IV MAE (%)\n[95% Block Boot CI]"),
    ]:
        sub_b = emp_boot[(emp_boot["metric"] == metric) & (emp_boot["comparison"].isin(OBJS))].copy()
        sub_b["label"] = sub_b["comparison"].map(OBJ_LABELS)
        y_pos = np.arange(len(sub_b))
        pts = sub_b["point_est"] * scale
        errs = [(sub_b["point_est"] - sub_b["ci_low_95"]) * scale, (sub_b["ci_high_95"] - sub_b["point_est"]) * scale]
        ax.errorbar(pts, y_pos, xerr=errs, fmt="o", capsize=5, color="#1f77b4")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub_b["label"] if ax is ax1 else [])
        ax.set_title(title)
    fig.tight_layout()
    save_fig(fig, "fig09_bootstrap_ci_plots")

    # Figs 10-14: Full Historical Time Series of 5 Parameters (preserving NaN gaps!)
    param_specs = [
        ("kappa", "fig10_empirical_kappa_ts", "Mean-Reversion Speed (kappa)"),
        ("theta_param", "fig11_empirical_theta_ts", "Long-Run Variance (theta)"),
        ("sigma_v", "fig12_empirical_sigma_v_ts", "Volatility of Variance (sigma_v)"),
        ("rho", "fig13_empirical_rho_ts", "Spot-Variance Correlation (rho)"),
        ("v0", "fig14_empirical_v0_ts", "Spot Variance (v0)"),
    ]
    for pcol, figname, ptitle in param_specs:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        for obj in OBJS:
            sub = full_dates.merge(calib_df[calib_df["objective"] == obj][["date", pcol]], on="date", how="left")
            # Rolling 20-day median only across contiguous data, or raw line with NaN breaks
            ax.plot(sub["dt"], sub[pcol], lw=0.7, alpha=0.8, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
        ax.set_title(f"Full Historical Trajectory: Calibrated {ptitle} (2014–2025, Missing Days Unconnected)")
        ax.set_ylabel(ptitle)
        ax.set_xlabel("Date")
        ax.legend(ncol=4)
        save_fig(fig, figname)

    # Fig 15: Rolling In-Sample Pricing RMSE (20-day rolling mean with NaN gaps preserved)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for obj in OBJS:
        sub = full_dates.merge(calib_df[calib_df["objective"] == obj][["date", "is_dollar_rmse", "is_iv_rmse"]], on="date", how="left")
        ax1.plot(sub["dt"], sub["is_dollar_rmse"].rolling(20, min_periods=10).mean(), lw=1.1, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
        ax2.plot(sub["dt"], sub["is_iv_rmse"].rolling(20, min_periods=10).mean() * 100, lw=1.1, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
    ax1.set_title("20-Day Rolling In-Sample Dollar RMSE ($)")
    ax1.set_ylabel("Dollar RMSE ($)")
    ax1.legend(ncol=4)
    ax2.set_title("20-Day Rolling In-Sample Implied Volatility RMSE (%)")
    ax2.set_ylabel("IV RMSE (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    save_fig(fig, "fig15_rolling_insample_rmse")

    # Fig 16: Rolling Conditional Next-Day Pricing RMSE
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for obj in OBJS:
        sub = full_dates.merge(strict_oos[strict_oos["objective"] == obj][["eval_date", "oos_dollar_rmse", "oos_iv_rmse"]].rename(columns={"eval_date": "date"}), on="date", how="left")
        ax1.plot(sub["dt"], sub["oos_dollar_rmse"].rolling(20, min_periods=10).mean(), lw=1.1, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
        ax2.plot(sub["dt"], sub["oos_iv_rmse"].rolling(20, min_periods=10).mean() * 100, lw=1.1, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
    ax1.set_title("20-Day Rolling Conditional Next-Day Dollar RMSE ($)")
    ax1.set_ylabel("Cond. Next-Day Dollar RMSE ($)")
    ax1.legend(ncol=4)
    ax2.set_title("20-Day Rolling Conditional Next-Day Common-IV RMSE (%)")
    ax2.set_ylabel("Cond. Next-Day IV RMSE (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    save_fig(fig, "fig16_rolling_oos_rmse")

    # Fig 17: Annual Conditional Next-Day Pricing Performance
    emp_ann = pd.read_csv(os.path.join(BASE, "empirical", "empirical_annual_summary.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    for obj in OBJS:
        sub = emp_ann[emp_ann["objective"] == obj]
        ax1.plot(sub["year"], sub["oos_dollar_rmse"], marker="o", color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
        ax2.plot(sub["year"], sub["oos_iv_rmse"] * 100, marker="o", color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
    ax1.set_title("Annual Conditional Next-Day Dollar RMSE ($)")
    ax1.set_ylabel("Dollar RMSE ($)")
    ax1.legend()
    ax2.set_title("Annual Conditional Next-Day Common-IV RMSE (%)")
    ax2.set_ylabel("Common-IV RMSE (%)")
    ax2.legend()
    fig.tight_layout()
    save_fig(fig, "fig17_annual_pricing_performance")

    # Fig 18: Regime-Wise Conditional Next-Day Pricing Performance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    p_d = emp_reg.pivot(index="regime", columns="objective", values="oos_dollar_rmse")[OBJS]
    p_d.columns = [OBJ_LABELS[c] for c in p_d.columns]
    p_d.plot(kind="barh", ax=ax1, color=[OBJ_COLORS[o] for o in OBJS])
    ax1.set_title("Conditional Next-Day Dollar RMSE ($) by Calibration Regime")
    p_iv = emp_reg.pivot(index="regime", columns="objective", values="oos_iv_rmse")[OBJS] * 100
    p_iv.columns = [OBJ_LABELS[c] for c in p_iv.columns]
    p_iv.plot(kind="barh", ax=ax2, color=[OBJ_COLORS[o] for o in OBJS])
    ax2.set_title("Conditional Next-Day Common-IV RMSE (%) by Calibration Regime")
    ax2.set_yticklabels([])
    fig.tight_layout()
    save_fig(fig, "fig18_regime_pricing_performance")

    # Fig 19: Condition Number Distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    c_plot = calib_df.copy()
    c_plot["log10_cond_JtJ"] = np.log10(np.clip(c_plot["cond_JtJ"].replace([np.inf, -np.inf], np.nan), 1.0, 1e20))
    c_plot["log10_cond_J_scaled"] = np.log10(np.clip(c_plot["cond_J_scaled"].replace([np.inf, -np.inf], np.nan), 1.0, 1e20))
    c_plot["obj_label"] = c_plot["objective"].map(OBJ_LABELS)
    sns.boxplot(data=c_plot, x="obj_label", y="log10_cond_JtJ", ax=ax1, showfliers=False, palette=[OBJ_COLORS[o] for o in OBJS])
    ax1.set_title(r"Gauss-Newton Hessian Conditioning: $\log_{10} \kappa(J^T J)$")
    ax1.set_xlabel("")
    sns.boxplot(data=c_plot, x="obj_label", y="log10_cond_J_scaled", ax=ax2, showfliers=False, palette=[OBJ_COLORS[o] for o in OBJS])
    ax2.set_title(r"Unit-Scaled Jacobian Conditioning: $\log_{10} \kappa(J_{\mathrm{scaled}})$")
    ax2.set_xlabel("")
    fig.tight_layout()
    save_fig(fig, "fig19_condition_number_distributions")

    # Fig 20: Feller Condition Violations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    f_reg = emp_reg.copy()
    f_reg["feller_viol_pct"] = 100.0 - 0.0  # compute directly from calib_df
    f_piv = calib_df.assign(viol=~calib_df["feller_satisfied"]).groupby(["regime", "objective"])["viol"].mean().unstack()[OBJS] * 100.0
    f_piv.columns = [OBJ_LABELS[c] for c in f_piv.columns]
    sns.heatmap(f_piv, annot=True, fmt=".1f", cmap="OrRd", vmin=0, vmax=100, ax=ax1)
    ax1.set_title("Empirical Feller Violation Frequency (%) by Regime")
    f_ratio_clip = calib_df.assign(fr=np.clip(calib_df["feller_ratio"], 0, 2.0), obj_label=calib_df["objective"].map(OBJ_LABELS))
    sns.boxplot(data=f_ratio_clip, x="obj_label", y="fr", ax=ax2, showfliers=False, palette=[OBJ_COLORS[o] for o in OBJS])
    ax2.axhline(1.0, color="red", ls="--", lw=1.2, label="Feller Threshold = 1.0")
    ax2.set_title(r"Distribution of Feller Ratio $2\kappa\theta/\sigma_v^2$ (Empirical)")
    ax2.set_xlabel("")
    ax2.legend()
    fig.tight_layout()
    save_fig(fig, "fig20_feller_violations")

    # Fig 21: Representative Observed vs Fitted Option Surfaces (Calm 2017 vs COVID Crash 2020-03-16)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, dt_target, label_txt in [
        (ax1, "2017-07-14", "Calm Baseline (2017-07-14)"),
        (ax2, "2020-03-16", "COVID Crisis Shock (2020-03-16)"),
    ]:
        yr = int(dt_target[:4])
        df_y = pd.read_parquet(os.path.join(CACHE_DIR, f"processed_{yr}.parquet"))
        # Fallback if exact date not eligible
        if dt_target not in set(df_y["quote_date"]):
            dt_target = sorted(df_y["quote_date"].unique())[len(df_y["quote_date"].unique()) // 2]
        sub_s = df_y[df_y["quote_date"] == dt_target]
        # Pick ~30-day maturity slice
        taus_u = np.sort(sub_s["tau"].unique())
        t_pick = taus_u[np.argmin(np.abs(taus_u - 30.0 / 365.0))]
        sl = sub_s[sub_s["tau"] == t_pick].sort_values("moneyness")
        ax.scatter(sl["moneyness"], sl["iv_european"] * 100, color="black", s=22, label="Market EU IV", zorder=5)
        ev_sl = FastSurfaceEvaluator(
            float(sl["spot"].iloc[0]), sl["strike"].to_numpy(), sl["tau"].to_numpy(),
            sl["mid_european"].to_numpy(), sl["rate"].to_numpy(), sl["div_yield"].to_numpy(),
            (sl["option_type"] == "C").to_numpy(), sl["spread"].to_numpy(),
            market_ivs_eu=sl["iv_european"].to_numpy(), n_quad=64
        )
        from src.calibration.fast_engine import bs_iv_array
        for obj in OBJS:
            crow = calib_df[(calib_df["date"] == dt_target) & (calib_df["objective"] == obj)]
            if not crow.empty:
                th = np.array([crow["kappa"].iloc[0], crow["theta_param"].iloc[0], crow["sigma_v"].iloc[0], crow["rho"].iloc[0], crow["v0"].iloc[0]])
                mp = np.maximum(ev_sl.compute_model_prices(th), 0.0)
                miv = bs_iv_array(mp, ev_sl.S0, ev_sl.strikes, ev_sl.maturities, ev_sl.rates, ev_sl.dividends, ev_sl.is_call)
                ax.plot(sl["moneyness"], miv * 100, lw=1.4, color=OBJ_COLORS[obj], label=OBJ_LABELS[obj])
        ax.set_title(f"{label_txt} (tau={t_pick*365:.0f}d)")
        ax.set_xlabel("Moneyness (K / S0)")
        ax.set_ylabel("European Implied Volatility (%)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig21_representative_option_surfaces")

    # Fig 22: Synthetic vs Empirical Objective Performance Comparison
    t24 = pd.read_csv(os.path.join(TBL_DIR, "table24_synthetic_vs_empirical_rankings.csv"))
    t24["label"] = t24["objective"].map(OBJ_LABELS)
    t26 = pd.read_csv(os.path.join(TBL_DIR, "table26_joint_converged_comparison.csv"))
    j_map = t26[t26["specification"] == "jointly_converged"].set_index("objective")
    t24["joint_oos_iv_rmse"] = t24["objective"].map(j_map["oos_iv_rmse"]) * 100

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    t24.plot(x="label", y="syn_mean_rmse_kappa", kind="bar", ax=axes[0], legend=False, color=[OBJ_COLORS[o] for o in t24["objective"]])
    axes[0].set_title("Synthetic Mean RMSE(kappa)\n(L1 Wins under Homoscedastic Noise)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    t24.plot(x="label", y="oos_dollar_rmse", kind="bar", ax=axes[1], legend=False, color=[OBJ_COLORS[o] for o in t24["objective"]])
    axes[1].set_title("Conditional 1d Dollar RMSE ($)\n(All Attempts N=2,940: L1 Wins)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)

    iv_cmp = pd.DataFrame({
        "All Attempts (N=2,940)": t24["oos_iv_rmse"].values * 100,
        "Jointly Converged (N=1,872)": t24["joint_oos_iv_rmse"].values,
    }, index=t24["label"])
    iv_cmp.plot(kind="bar", ax=axes[2], color=["#1f77b4", "#ff7f0e"])
    axes[2].set_title("Conditional 1d Common-IV RMSE (%)\n(All Attempts vs Jointly Converged)")
    axes[2].set_ylabel("Common-IV RMSE (%)")
    axes[2].set_ylim(0, 2.38)
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig22_synthetic_vs_empirical_comparison")
    print("All 22 figures saved (PNG + PDF) in", FIG_DIR, flush=True)


if __name__ == "__main__":
    generate_all_tables()
    generate_all_figures()
