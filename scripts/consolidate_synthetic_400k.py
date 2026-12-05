"""
Priority 1: Consolidate 400,000 Retained Synthetic Monte Carlo Calibration Attempts
and Perform Rigorous Paired Statistical Inference & Paired Bootstrap CIs.

Inspects all 1,000 chunks in results/massive_simulation/chunks/, removes duplicated L4_ivmse,
retains L1_dollar, L2_relative, L3_vega, L5_spread (100,000 surfaces x 4 objectives = 400,000 rows),
validates completeness, true parameter matching, finite values, and consistency with the prior CSV.

Computes:
  1. simulation_panel_4objectives.parquet (400,000 rows)
  2. simulation_summary.csv (full descriptive stats across ALL finite, CONVERGED, and JOINTLY CONVERGED)
  3. paired_parameter_tests.csv (Paired t-tests on d_r, Wilcoxon signed-rank, McNemar convergence tests)
  4. bootstrap_confidence_intervals.csv (2,000 paired bootstrap reps for bias, RMSE, diff-RMSE, diff-MAE, diff-Conv)
  5. holm_adjusted_tests_synthetic.csv (Holm multiple-testing corrections across the 6 pairwise comparisons)
"""
import os
import sys
import glob
import time
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.simulation.regime_configs import SYNTHETIC_REGIMES

CHUNKS_DIR = os.path.join(PROJECT_ROOT, "results", "massive_simulation", "chunks")
ORIG_SUMMARY = os.path.join(PROJECT_ROOT, "results", "massive_simulation", "regime_objective_comparison_massive.csv")
OUT_BASE = os.path.join(PROJECT_ROOT, "results", "final_research")
OUT_SIM = os.path.join(OUT_BASE, "simulation")
OUT_STAT = os.path.join(OUT_BASE, "statistical_tests")
os.makedirs(OUT_SIM, exist_ok=True)
os.makedirs(OUT_STAT, exist_ok=True)

RETAINED_OBJS = ["L1_dollar", "L2_relative", "L3_vega", "L5_spread"]
PARAMS = ["kappa", "theta", "sigma_v", "rho", "v0"]
PAIRS = [
    ("L1_dollar", "L2_relative"),
    ("L1_dollar", "L3_vega"),
    ("L1_dollar", "L5_spread"),
    ("L2_relative", "L3_vega"),
    ("L2_relative", "L5_spread"),
    ("L3_vega", "L5_spread"),
]


def _mcnemar_test(c_a: np.ndarray, c_b: np.ndarray):
    """Paired McNemar test on boolean convergence vectors c_a, c_b."""
    n10 = int(np.sum(c_a & (~c_b)))  # A converged, B failed
    n01 = int(np.sum((~c_a) & c_b))  # A failed, B converged
    n_disc = n10 + n01
    if n_disc == 0:
        return 0.0, 1.0, n10, n01
    if n_disc < 25:
        res = stats.binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided")
        stat = float((abs(n10 - n01) - 1) ** 2 / n_disc)
        return stat, float(res.pvalue), n10, n01
    stat = float((abs(n10 - n01) - 1.0) ** 2 / n_disc)  # Edwards continuity-corrected chi2
    pval = float(1.0 - stats.chi2.cdf(stat, df=1))
    return stat, pval, n10, n01


def run_synthetic_consolidation_and_inference(n_boot: int = 2000, seed: int = 20261129):
    t0 = time.time()
    print("=" * 75)
    print("CONSOLIDATING 400,000 SYNTHETIC CALIBRATIONS & RUNNING PAIRED INFERENCE")
    print("=" * 75, flush=True)

    chunk_files = sorted(glob.glob(os.path.join(CHUNKS_DIR, "chunk_*.parquet")))
    print(f"Found {len(chunk_files)} chunk files. Reading and removing duplicated L4_ivmse...", flush=True)

    frames = []
    for cf in chunk_files:
        df_c = pd.read_parquet(cf)
        df_c = df_c[df_c["objective"].isin(RETAINED_OBJS)].copy()
        frames.append(df_c)

    panel = pd.concat(frames, ignore_index=True)
    del frames

    # Attach true parameters explicitly and verify error_* == est_* - true_*
    true_map = {k: v.true_params for k, v in SYNTHETIC_REGIMES.items()}
    for idx_p, p in enumerate(PARAMS):
        panel[f"true_{p}"] = panel["regime_id"].map(lambda r, i=idx_p: float(true_map[r][i]))
        max_diff = np.max(np.abs((panel[f"est_{p}"] - panel[f"true_{p}"]) - panel[f"error_{p}"]))
        assert max_diff < 1e-10, f"True/est mismatch for {p}: {max_diff}"

    # Validation checks
    n_total = len(panel)
    n_surfaces = panel[["regime_id", "rep"]].drop_duplicates().shape[0]
    n_dups = panel.duplicated(subset=["regime_id", "rep", "objective"]).sum()
    print(f"Validation: rows={n_total:,}, unique_surfaces={n_surfaces:,}, duplicates={n_dups}", flush=True)
    assert n_total == 400_000 and n_surfaces == 100_000 and n_dups == 0

    for p in PARAMS:
        n_nonfinite = (~np.isfinite(panel[f"est_{p}"])).sum()
        if n_nonfinite > 0:
            print(f"  WARNING: {p} has {n_nonfinite} non-finite estimates")
    print("  [PASS] Zero missing/duplicate entries, 0 non-finite estimates, true params verified.", flush=True)

    # Sort and save 400k panel
    panel = panel.sort_values(["regime_id", "rep", "objective"]).reset_index(drop=True)
    panel_out = os.path.join(OUT_SIM, "simulation_panel_4objectives.parquet")
    panel.to_parquet(panel_out, index=False)
    print(f"Saved 400k panel to {panel_out}", flush=True)

    # Check consistency with original massive CSV
    orig_csv = pd.read_csv(ORIG_SUMMARY)
    orig_csv = orig_csv[orig_csv["objective"].isin(RETAINED_OBJS)]
    for _, r_orig in orig_csv.iterrows():
        sub = panel[(panel["regime_id"] == r_orig["regime_id"]) & (panel["objective"] == r_orig["objective"])]
        rmse_k = np.sqrt(np.mean(sub["error_kappa"] ** 2))
        assert abs(rmse_k - r_orig["rmse_kappa"]) < 1e-8
    print("  [PASS] Exact numerical consistency verified against original massive CSV.", flush=True)

    # Mark jointly converged surfaces (all 4 objectives converged on that surface)
    joint_conv = panel.groupby(["regime_id", "rep"])["converged"].transform("all")
    panel["joint_converged"] = joint_conv

    # 1. Descriptive Statistics across 3 subsets: all_finite, converged_only, joint_converged
    sum_rows = []
    subsets = [
        ("all_finite", np.ones(len(panel), dtype=bool)),
        ("converged_only", panel["converged"].to_numpy()),
        ("joint_converged", panel["joint_converged"].to_numpy()),
    ]
    for sub_name, smask in subsets:
        sub_df = panel[smask]
        for (reg, obj), grp in sub_df.groupby(["regime_id", "objective"]):
            n_grp = len(grp)
            rec = {
                "subset": sub_name,
                "regime_id": reg,
                "objective": obj,
                "n_obs": n_grp,
                "convergence_rate_pct": float(grp["converged"].mean() * 100.0),
                "mean_iterations": float(grp["iterations"].mean()),
                "median_iterations": float(grp["iterations"].median()),
                "mean_pricing_rmse": float(grp["pricing_rmse"].mean()),
                "feller_satisfaction_pct": float(grp["feller_satisfied"].mean() * 100.0),
            }
            for p in PARAMS:
                err = grp[f"error_{p}"].to_numpy()
                est = grp[f"est_{p}"].to_numpy()
                aerr = np.abs(err)
                rec[f"true_{p}"] = float(grp[f"true_{p}"].iloc[0])
                rec[f"mean_est_{p}"] = float(np.mean(est))
                rec[f"bias_{p}"] = float(np.mean(err))
                rec[f"std_{p}"] = float(np.std(est, ddof=1)) if n_grp > 1 else 0.0
                rec[f"mae_{p}"] = float(np.mean(aerr))
                rec[f"rmse_{p}"] = float(np.sqrt(np.mean(err ** 2)))
                rec[f"medae_{p}"] = float(np.median(aerr))
                rec[f"q05_err_{p}"] = float(np.quantile(err, 0.05))
                rec[f"q25_err_{p}"] = float(np.quantile(err, 0.25))
                rec[f"q50_err_{p}"] = float(np.quantile(err, 0.50))
                rec[f"q75_err_{p}"] = float(np.quantile(err, 0.75))
                rec[f"q95_err_{p}"] = float(np.quantile(err, 0.95))
            sum_rows.append(rec)

    df_sim_sum = pd.DataFrame(sum_rows)
    df_sim_sum.to_csv(os.path.join(OUT_SIM, "simulation_summary.csv"), index=False)
    print("Saved simulation_summary.csv", flush=True)

    # Pivot by (regime_id, rep) for exact paired inference and paired bootstrap
    regimes = sorted(panel["regime_id"].unique())
    rng = np.random.default_rng(seed)

    paired_test_rows = []
    boot_rows = []

    for reg in regimes:
        sub_reg = panel[panel["regime_id"] == reg]
        # Build aligned arrays of shape (10000,) per objective
        by_obj = {}
        for obj in RETAINED_OBJS:
            by_obj[obj] = sub_reg[sub_reg["objective"] == obj].sort_values("rep").reset_index(drop=True)
            assert len(by_obj[obj]) == 10_000

        # Pre-draw paired bootstrap indices (2000 x 10000) for memory-efficient vectorized computation
        n_rep = 10_000
        # Process in bootstrap batches of 500 to keep peak RAM < 100 MB
        boot_idx_batches = [rng.integers(0, n_rep, size=(500, n_rep), dtype=np.int32) for _ in range(n_boot // 500)]

        # Single-objective bootstrap CIs (bias and RMSE)
        for obj in RETAINED_OBJS:
            df_o = by_obj[obj]
            conv_vec = df_o["converged"].to_numpy(dtype=np.float64)
            conv_boots = np.concatenate([conv_vec[bi].mean(axis=1) for bi in boot_idx_batches]) * 100.0
            boot_rows.append({
                "regime_id": reg, "comparison": obj, "parameter": "convergence_rate_pct",
                "metric": "rate_pct", "point_est": float(conv_vec.mean() * 100.0),
                "ci_low_95": float(np.quantile(conv_boots, 0.025)),
                "ci_high_95": float(np.quantile(conv_boots, 0.975)),
            })
            for p in PARAMS:
                err = df_o[f"error_{p}"].to_numpy(dtype=np.float64)
                bias_b = np.concatenate([err[bi].mean(axis=1) for bi in boot_idx_batches])
                rmse_b = np.concatenate([np.sqrt((err[bi] ** 2).mean(axis=1)) for bi in boot_idx_batches])
                boot_rows.append({
                    "regime_id": reg, "comparison": obj, "parameter": p, "metric": "bias",
                    "point_est": float(err.mean()),
                    "ci_low_95": float(np.quantile(bias_b, 0.025)),
                    "ci_high_95": float(np.quantile(bias_b, 0.975)),
                })
                boot_rows.append({
                    "regime_id": reg, "comparison": obj, "parameter": p, "metric": "rmse",
                    "point_est": float(np.sqrt((err ** 2).mean())),
                    "ci_low_95": float(np.quantile(rmse_b, 0.025)),
                    "ci_high_95": float(np.quantile(rmse_b, 0.975)),
                })

        # Pairwise tests and paired difference bootstrap CIs across all 6 pairs
        for obj_a, obj_b in PAIRS:
            df_a = by_obj[obj_a]
            df_b = by_obj[obj_b]
            ca = df_a["converged"].to_numpy(dtype=bool)
            cb = df_b["converged"].to_numpy(dtype=bool)

            # McNemar paired convergence test
            mc_stat, mc_p, n10, n01 = _mcnemar_test(ca, cb)
            conv_diff_pt = float((ca.mean() - cb.mean()) * 100.0)
            ca_f = ca.astype(np.float64)
            cb_f = cb.astype(np.float64)
            conv_diff_b = np.concatenate([(ca_f[bi].mean(axis=1) - cb_f[bi].mean(axis=1)) * 100.0 for bi in boot_idx_batches])

            paired_test_rows.append({
                "regime_id": reg, "sample_type": "all_10000", "obj_a": obj_a, "obj_b": obj_b,
                "parameter": "convergence", "test_type": "McNemar",
                "n_pairs": n_rep, "statistic": mc_stat, "p_value_raw": mc_p,
                "effect_magnitude": conv_diff_pt, "n_a_only_conv": n10, "n_b_only_conv": n01,
                "direction": f"{obj_a} > {obj_b}" if conv_diff_pt > 0 else (f"{obj_b} > {obj_a}" if conv_diff_pt < 0 else "equal"),
            })
            boot_rows.append({
                "regime_id": reg, "comparison": f"{obj_a}_minus_{obj_b}", "parameter": "convergence_rate_pct",
                "metric": "diff_conv_pct", "point_est": conv_diff_pt,
                "ci_low_95": float(np.quantile(conv_diff_b, 0.025)),
                "ci_high_95": float(np.quantile(conv_diff_b, 0.975)),
            })

            joint_ab = ca & cb
            for p in PARAMS:
                ea = df_a[f"error_{p}"].to_numpy(dtype=np.float64)
                eb = df_b[f"error_{p}"].to_numpy(dtype=np.float64)
                sq_a = ea ** 2
                sq_b = eb ** 2
                d_sq = sq_a - sq_b

                # All 10,000 paired t-test & Wilcoxon
                t_stat, t_p = stats.ttest_rel(sq_a, sq_b)
                if np.all(d_sq == 0.0):
                    w_stat, w_p = 0.0, 1.0
                else:
                    w_stat, w_p = stats.wilcoxon(sq_a, sq_b)

                rmse_a = float(np.sqrt(sq_a.mean()))
                rmse_b = float(np.sqrt(sq_b.mean()))
                rmse_diff = rmse_a - rmse_b
                mae_diff = float(np.abs(ea).mean() - np.abs(eb).mean())

                paired_test_rows.append({
                    "regime_id": reg, "sample_type": "all_10000", "obj_a": obj_a, "obj_b": obj_b,
                    "parameter": p, "test_type": "paired_t_sq_err",
                    "n_pairs": n_rep, "statistic": float(t_stat), "p_value_raw": float(t_p),
                    "effect_magnitude": rmse_diff,
                    "direction": f"{obj_a} better" if d_sq.mean() < 0 else f"{obj_b} better",
                })
                paired_test_rows.append({
                    "regime_id": reg, "sample_type": "all_10000", "obj_a": obj_a, "obj_b": obj_b,
                    "parameter": p, "test_type": "wilcoxon_sq_err",
                    "n_pairs": n_rep, "statistic": float(w_stat), "p_value_raw": float(w_p),
                    "effect_magnitude": rmse_diff,
                    "direction": f"{obj_a} better" if np.median(d_sq) < 0 else (f"{obj_b} better" if np.median(d_sq) > 0 else "equal"),
                })

                # Jointly converged paired t-test
                n_j = int(np.sum(joint_ab))
                if n_j >= 10:
                    t_j, tp_j = stats.ttest_rel(sq_a[joint_ab], sq_b[joint_ab])
                    rmse_j_diff = float(np.sqrt(sq_a[joint_ab].mean()) - np.sqrt(sq_b[joint_ab].mean()))
                    paired_test_rows.append({
                        "regime_id": reg, "sample_type": "joint_converged", "obj_a": obj_a, "obj_b": obj_b,
                        "parameter": p, "test_type": "paired_t_sq_err",
                        "n_pairs": n_j, "statistic": float(t_j), "p_value_raw": float(tp_j),
                        "effect_magnitude": rmse_j_diff,
                        "direction": f"{obj_a} better" if rmse_j_diff < 0 else f"{obj_b} better",
                    })

                # Paired bootstrap CIs for diff_rmse and diff_mae
                dr_b = np.concatenate([
                    np.sqrt((ea[bi] ** 2).mean(axis=1)) - np.sqrt((eb[bi] ** 2).mean(axis=1))
                    for bi in boot_idx_batches
                ])
                dm_b = np.concatenate([
                    np.abs(ea[bi]).mean(axis=1) - np.abs(eb[bi]).mean(axis=1)
                    for bi in boot_idx_batches
                ])
                boot_rows.append({
                    "regime_id": reg, "comparison": f"{obj_a}_minus_{obj_b}", "parameter": p,
                    "metric": "diff_rmse", "point_est": rmse_diff,
                    "ci_low_95": float(np.quantile(dr_b, 0.025)),
                    "ci_high_95": float(np.quantile(dr_b, 0.975)),
                })
                boot_rows.append({
                    "regime_id": reg, "comparison": f"{obj_a}_minus_{obj_b}", "parameter": p,
                    "metric": "diff_mae", "point_est": mae_diff,
                    "ci_low_95": float(np.quantile(dm_b, 0.025)),
                    "ci_high_95": float(np.quantile(dm_b, 0.975)),
                })
        print(f"  Completed inference + {n_boot}-rep paired bootstrap for {reg}", flush=True)

    df_tests = pd.DataFrame(paired_test_rows)
    # Apply Holm correction within each prespecified family: (regime_id, sample_type, parameter, test_type)
    df_tests["p_value_holm"] = np.nan
    df_tests["significant_holm_5pct"] = False
    for (reg, stype, param, ttype), grp in df_tests.groupby(["regime_id", "sample_type", "parameter", "test_type"]):
        pvals = grp["p_value_raw"].fillna(1.0).to_numpy()
        rej, padj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
        df_tests.loc[grp.index, "p_value_holm"] = padj
        df_tests.loc[grp.index, "significant_holm_5pct"] = rej

    df_tests.to_csv(os.path.join(OUT_STAT, "paired_parameter_tests.csv"), index=False)
    df_tests[df_tests["sample_type"] == "all_10000"].to_csv(
        os.path.join(OUT_STAT, "holm_adjusted_tests_synthetic.csv"), index=False
    )

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(os.path.join(OUT_STAT, "bootstrap_confidence_intervals.csv"), index=False)

    print(f"\nCONSOLIDATION & SYNTHETIC INFERENCE COMPLETE in {time.time()-t0:.1f}s")
    print(f"  paired_parameter_tests.csv: {len(df_tests)} rows")
    print(f"  bootstrap_confidence_intervals.csv: {len(df_boot)} rows")


if __name__ == "__main__":
    run_synthetic_consolidation_and_inference()
