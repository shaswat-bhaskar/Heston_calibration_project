"""
10-Regime Massive Monte Carlo Simulation Engine (Memory-Optimized Streaming).

Engineered for ultra-scale simulations (e.g., 10,000 to 100,000+ replications)
under strict RAM constraints (< 100 MB steady-state footprint).

Key Architectural Innovations:
  1. O(1) Memory Footprint:
     - Flushes in compact parquet chunks (default 100 surfaces per chunk).
     - Buffer is cleared immediately with gc.collect() after each flush.
     - Never accumulates full panels in RAM.
  2. Welford's Algorithm for Online Sufficient Statistics:
     - Maintains exact running mean, M2 (variance), MSE, RMSE, min, max on-the-fly.
     - Instant summary calculation with zero array storage overhead (< 50 KB).
  3. Multi-Processing Across CPU Cores:
     - Configurable worker pool (default 4-6 workers) utilizing multi-core architecture.
  4. Resilient Chunk Manifest Checkpointing:
     - Inspects existing chunk parquet files on disk. Resumes seamlessly without
       re-calculating any completed replication.
  5. Live Heartbeat & Telemetry:
     - Displays live RSS memory usage (via psutil), throughput (surfaces/sec), and ETA.
"""

import sys, os, time, argparse, json, gc
import numpy as np
import pandas as pd
import psutil
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Force UTF-8 stdout
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.simulation.regime_configs import SYNTHETIC_REGIMES, get_all_regimes
from src.simulation.synthetic_surface import build_synthetic_surface
from src.simulation.noise import add_gaussian_price_noise, add_synthetic_spreads, compute_obs_ivs
from src.simulation.monte_carlo import calibrate_one_surface, OBJECTIVE_MAP

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "results", "massive_simulation")


class WelfordAccumulator:
    """
    Computes exact running mean, sample variance, RMSE, and min/max
    using Welford's algorithm in O(1) memory.
    """
    def __init__(self, param_names: List[str]):
        self.count = 0
        self.converged_count = 0
        self.feller_satisfied_count = 0
        self.total_iterations = 0
        self.total_pricing_rmse = 0.0
        
        # Parameter error tracking
        self.param_names = param_names
        self.mean_err = {p: 0.0 for p in param_names}
        self.M2_err = {p: 0.0 for p in param_names}
        self.sum_sq_err = {p: 0.0 for p in param_names}
        self.min_err = {p: float("inf") for p in param_names}
        self.max_err = {p: float("-inf") for p in param_names}
    
    def update(self, rec: Dict[str, Any]):
        self.count += 1
        if rec.get("converged", False):
            self.converged_count += 1
        if rec.get("feller_satisfied", False):
            self.feller_satisfied_count += 1
        self.total_iterations += rec.get("iterations", 0)
        self.total_pricing_rmse += rec.get("pricing_rmse", 0.0)
        
        for p in self.param_names:
            err = rec.get(f"error_{p}", None)
            if err is not None and not np.isnan(err):
                # Update sum of squares
                self.sum_sq_err[p] += err ** 2
                
                # Welford update
                delta = err - self.mean_err[p]
                self.mean_err[p] += delta / self.count
                delta2 = err - self.mean_err[p]
                self.M2_err[p] += delta * delta2
                
                # Min / Max
                if err < self.min_err[p]:
                    self.min_err[p] = err
                if err > self.max_err[p]:
                    self.max_err[p] = err

    def to_dict(self) -> Dict[str, Any]:
        if self.count == 0:
            return {}
        res = {
            "n_reps": self.count,
            "convergence_rate_pct": (self.converged_count / self.count) * 100.0,
            "mean_iterations": self.total_iterations / self.count,
            "mean_pricing_rmse": self.total_pricing_rmse / self.count,
            "feller_satisfaction_pct": (self.feller_satisfied_count / self.count) * 100.0,
        }
        for p in self.param_names:
            var = (self.M2_err[p] / (self.count - 1)) if self.count > 1 else 0.0
            res[f"bias_{p}"] = self.mean_err[p]
            res[f"std_{p}"] = np.sqrt(max(var, 0.0))
            res[f"rmse_{p}"] = np.sqrt(self.sum_sq_err[p] / self.count)
            res[f"min_err_{p}"] = self.min_err[p]
            res[f"max_err_{p}"] = self.max_err[p]
        return res


def parse_args():
    parser = argparse.ArgumentParser(description="10-Regime Massive Memory-Optimized Monte Carlo Calibration")
    parser.add_argument("--replications", type=int, default=10000,
                        help="Replications per regime (default: 10,000 for 100,000 total surfaces)")
    parser.add_argument("--chunk-size", type=int, default=100,
                        help="Replications per parquet chunk to keep RAM minimal (default: 100)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel worker processes (default: 4, leaves cores free for OS)")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUT_DIR,
                        help="Output directory for chunks and summaries")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master random seed")
    parser.add_argument("--max-iter", type=int, default=50,
                        help="Maximum LM iterations per objective")
    parser.add_argument("--n-quad", type=int, default=64,
                        help="Quadrature nodes for pricer")
    return parser.parse_args()


def _run_single_surface_calibration(args_tuple):
    """Worker function for single surface calibration."""
    (regime_dict, rep, seed, n_quad, max_iter, moneyness_grid, maturity_grid) = args_tuple
    
    true_params = np.array(regime_dict["true_params"])
    clean_surface = build_synthetic_surface(
        true_params=true_params,
        moneyness_grid=moneyness_grid,
        maturity_grid=maturity_grid,
        S0=100.0,
        r=0.02,
        q=0.015,
        n_quad=n_quad,
    )
    
    rng = np.random.default_rng(seed)
    noisy_surface = dict(clean_surface)
    noisy_surface = add_gaussian_price_noise(
        noisy_surface, sigma_noise=regime_dict["sigma_noise"], rng=rng
    )
    noisy_surface = add_synthetic_spreads(
        noisy_surface, spread_fraction=regime_dict["spread_fraction"]
    )
    noisy_surface = compute_obs_ivs(noisy_surface)
    
    calib_results = calibrate_one_surface(
        noisy_surface,
        objectives=list(OBJECTIVE_MAP.keys()),
        max_iter=max_iter,
        n_quad=n_quad,
    )
    
    rows = []
    for obj_name, res in calib_results.items():
        rec = {
            "regime_id": regime_dict["regime_id"],
            "rep": rep,
            "objective": obj_name,
            "converged": bool(res["converged"]),
            "iterations": int(res["iterations"]),
            "final_loss": float(res["final_loss"]),
            "pricing_rmse": float(res["pricing_rmse"]),
            "feller_satisfied": bool(res["feller_satisfied"]),
            "feller_ratio": float(res["feller_ratio"]),
            "error_kappa": float(res["error_kappa"]),
            "error_theta": float(res["error_theta"]),
            "error_sigma_v": float(res["error_sigma_v"]),
            "error_rho": float(res["error_rho"]),
            "error_v0": float(res["error_v0"]),
            "est_kappa": float(res["est_kappa"]),
            "est_theta": float(res["est_theta"]),
            "est_sigma_v": float(res["est_sigma_v"]),
            "est_rho": float(res["est_rho"]),
            "est_v0": float(res["est_v0"]),
        }
        rows.append(rec)
    return rows


def get_current_rss_mb() -> float:
    """Return current process RSS memory in Megabytes."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def run_massive_simulation():
    args = parse_args()
    chunks_dir = os.path.join(args.output_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    
    manifest_file = os.path.join(args.output_dir, "manifest.json")
    summary_file = os.path.join(args.output_dir, "regime_objective_comparison_massive.csv")
    
    # 1. Scan existing chunks for resumption
    completed_chunks = set()
    completed_reps_per_regime = {k: 0 for k in SYNTHETIC_REGIMES.keys()}
    
    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, "r") as f:
                manifest_data = json.load(f)
                completed_chunks = set(manifest_data.get("completed_chunks", []))
                completed_reps_per_regime = manifest_data.get("completed_reps", completed_reps_per_regime)
        except Exception:
            pass
    
    # Also inspect actual chunk files on disk
    for fname in os.listdir(chunks_dir):
        if fname.endswith(".parquet") and fname.startswith("chunk_"):
            completed_chunks.add(fname)
            # parse regime and end_rep: chunk_{regime_id}_{start}_{end}.parquet
            parts = fname.replace(".parquet", "").split("_")
            if len(parts) >= 4:
                reg_id = "_".join(parts[1:-2])
                try:
                    end_rep = int(parts[-1])
                    if reg_id in completed_reps_per_regime:
                        completed_reps_per_regime[reg_id] = max(completed_reps_per_regime[reg_id], end_rep)
                except ValueError:
                    pass
    
    regimes = get_all_regimes()
    param_names = ["kappa", "theta", "sigma_v", "rho", "v0"]
    moneyness_grid = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])
    maturity_grid = np.array([0.10, 0.25, 0.50, 1.00])
    
    total_surfaces = len(regimes) * args.replications
    total_calibrations = total_surfaces * len(OBJECTIVE_MAP)
    
    print("=" * 80)
    print("10-REGIME MASSIVE MONTE CARLO ENGINE (MEMORY-OPTIMIZED STREAMING)")
    print(f"  Target Replications Per Regime : {args.replications:,}")
    print(f"  Total Surface Replications     : {total_surfaces:,}")
    print(f"  Total LM Calibrations          : {total_calibrations:,}")
    print(f"  Chunk Flush Size               : {args.chunk_size} surfaces ({args.chunk_size * len(OBJECTIVE_MAP)} fits/chunk)")
    print(f"  Worker Processes               : {args.workers}")
    print(f"  Current Base RAM Usage         : {get_current_rss_mb():.2f} MB")
    print(f"  Storage Location               : {chunks_dir}")
    print("=" * 80)
    
    # Initialize Online Welford Accumulators per (regime_id, objective)
    accumulators = {}
    for reg in regimes:
        for obj in OBJECTIVE_MAP.keys():
            accumulators[(reg.regime_id, obj)] = WelfordAccumulator(param_names)
    
    # Replay existing chunks into Welford accumulators to restore exact state
    if completed_chunks:
        print(f"\n[Checkpoint] Replaying {len(completed_chunks)} existing chunks into memory accumulators...")
        t_replay = time.time()
        for cname in sorted(completed_chunks):
            cpath = os.path.join(chunks_dir, cname)
            try:
                chunk_df = pd.read_parquet(cpath)
                for rec in chunk_df.to_dict("records"):
                    key = (str(rec["regime_id"]), str(rec["objective"]))
                    if key in accumulators:
                        accumulators[key].update(rec)
            except Exception as e:
                print(f"  Warning reading {cname}: {e}")
        print(f"[Checkpoint] State restored in {time.time() - t_replay:.2f}s. Current RAM: {get_current_rss_mb():.2f} MB")
    
    t0_master = time.time()
    total_completed_surfaces = sum(min(completed_reps_per_regime.get(r.regime_id, 0), args.replications) for r in regimes)
    
    # Concurrency execution
    from concurrent.futures import ProcessPoolExecutor
    
    for r_idx, regime in enumerate(regimes, 1):
        start_rep = completed_reps_per_regime.get(regime.regime_id, 0)
        if start_rep >= args.replications:
            print(f"[{r_idx:02d}/10] Regime {regime.regime_id}: already completed ({start_rep}/{args.replications}). Skipping.")
            continue
        
        print(f"\n[{r_idx:02d}/10] Starting Regime: {regime.regime_id} — {regime.name}")
        print(f"       Resuming from rep {start_rep + 1} to {args.replications}...")
        
        regime_dict = {
            "regime_id": regime.regime_id,
            "name": regime.name,
            "true_params": list(regime.true_params),
            "sigma_noise": regime.sigma_noise,
            "spread_fraction": regime.spread_fraction,
        }
        
        chunk_buffer = []
        rep_cursor = start_rep
        
        while rep_cursor < args.replications:
            chunk_start = rep_cursor + 1
            chunk_end = min(rep_cursor + args.chunk_size, args.replications)
            chunk_filename = f"chunk_{regime.regime_id}_{chunk_start:06d}_{chunk_end:06d}.parquet"
            
            t_chunk_start = time.time()
            
            # Build tasks for this chunk
            tasks = []
            for rep in range(chunk_start, chunk_end + 1):
                rep_seed = args.seed + (r_idx * 1_000_000) + rep
                tasks.append((
                    regime_dict, rep, rep_seed, args.n_quad, args.max_iter,
                    moneyness_grid, maturity_grid
                ))
            
            # Execute chunk via ProcessPoolExecutor
            if args.workers > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as executor:
                    chunk_results = list(executor.map(_run_single_surface_calibration, tasks))
            else:
                chunk_results = [_run_single_surface_calibration(task) for task in tasks]
            
            # Flatten chunk rows
            flat_rows = []
            for res_list in chunk_results:
                for row in res_list:
                    flat_rows.append(row)
                    # Online update of accumulators
                    key = (row["regime_id"], row["objective"])
                    if key in accumulators:
                        accumulators[key].update(row)
            
            # Stream chunk directly to parquet
            chunk_path = os.path.join(chunks_dir, chunk_filename)
            df_chunk = pd.DataFrame(flat_rows)
            df_chunk.to_parquet(chunk_path, index=False)
            
            # Clear references and force garbage collection
            del df_chunk, flat_rows, chunk_results, tasks
            gc.collect()
            
            completed_chunks.add(chunk_filename)
            rep_cursor = chunk_end
            completed_reps_per_regime[regime.regime_id] = rep_cursor
            total_completed_surfaces += (chunk_end - chunk_start + 1)
            
            t_chunk_elapsed = time.time() - t_chunk_start
            reps_in_chunk = chunk_end - chunk_start + 1
            chunk_rate = reps_in_chunk / max(t_chunk_elapsed, 1e-6)
            
            # Overall progress & ETA
            elapsed_total = time.time() - t0_master
            pct_total = (total_completed_surfaces / total_surfaces) * 100.0
            rem_surfaces = total_surfaces - total_completed_surfaces
            avg_rate = total_completed_surfaces / max(elapsed_total, 1e-6)
            eta_sec = rem_surfaces / max(avg_rate, 1e-6)
            eta_min = eta_sec / 60.0
            
            rss_mb = get_current_rss_mb()
            
            print(f"  -> [{regime.regime_id}] Chk {chunk_start:06d}-{chunk_end:06d} ({reps_in_chunk} reps) in {t_chunk_elapsed:.1f}s "
                  f"[{chunk_rate:.1f} surf/s] | Total: {total_completed_surfaces:,}/{total_surfaces:,} ({pct_total:.2f}%) "
                  f"| RAM: {rss_mb:.1f} MB | ETA: {eta_min:.1f} min")
            
            # Save manifest & running summary periodically
            with open(manifest_file, "w") as f:
                json.dump({
                    "completed_chunks": list(completed_chunks),
                    "completed_reps": completed_reps_per_regime,
                    "total_completed_surfaces": total_completed_surfaces,
                    "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, f, indent=2)
            
            # Dump updated summary table
            summary_records = []
            for (reg_id, obj_name), acc in accumulators.items():
                if acc.count > 0:
                    rec = {"regime_id": reg_id, "objective": obj_name}
                    rec.update(acc.to_dict())
                    summary_records.append(rec)
            
            if summary_records:
                df_sum = pd.DataFrame(summary_records)
                df_sum.sort_values(["regime_id", "objective"], inplace=True)
                df_sum.to_csv(summary_file, index=False)

    t_master_elapsed = time.time() - t0_master
    print("\n" + "=" * 80)
    print(f"MASSIVE SIMULATION COMPLETE in {t_master_elapsed:.1f}s ({t_master_elapsed/3600:.2f} hours)")
    print(f"Final Output Summary: {summary_file}")
    print(f"All Chunks Saved to: {chunks_dir}")
    print("=" * 80)


if __name__ == "__main__":
    run_massive_simulation()

