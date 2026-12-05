"""
Statistical Analysis Suite for Heston Calibration Research.

Implements the inferential and diagnostic toolkit:
  1. Cross-objective parameter dispersion D_t(j,k) = ||Theta_t^(j) - Theta_t^(k)||
  2. Diebold-Mariano (1995) test for differential predictive accuracy
  3. Feller condition violation rate tracking
  4. Information matrix conditioning kappa(J^T J)
  5. Regime-conditioned summary statistics

References:
  - Diebold & Mariano (1995): "Comparing Predictive Accuracy"
  - Newey & West (1987): HAC variance estimator for DM tests
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


# =========================================================================
# 1. Cross-Objective Parameter Dispersion
# =========================================================================

def parameter_dispersion(
    theta_j: np.ndarray,
    theta_k: np.ndarray,
    norm_type: str = "L2",
) -> float:
    """
    Compute daily parameter dispersion between two objective-function estimates.
    
    D_t(j,k) = ||Theta_t^(j) - Theta_t^(k)||
    
    Args:
        theta_j, theta_k: 5-element parameter vectors
        norm_type: "L2" (Euclidean) or "Linf" (max absolute)
    """
    diff = np.asarray(theta_j) - np.asarray(theta_k)
    if norm_type == "L2":
        return float(np.linalg.norm(diff))
    elif norm_type == "Linf":
        return float(np.max(np.abs(diff)))
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")


def pairwise_dispersion_matrix(
    daily_params: Dict[str, np.ndarray],
    param_names: List[str] = None,
) -> pd.DataFrame:
    """
    Compute all pairwise dispersions for a single day.
    
    Args:
        daily_params: dict mapping objective name -> 5-element theta vector
        
    Returns:
        DataFrame with pairwise L2 dispersions
    """
    obj_names = sorted(daily_params.keys())
    n = len(obj_names)
    matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i + 1, n):
            d = parameter_dispersion(daily_params[obj_names[i]], daily_params[obj_names[j]])
            matrix[i, j] = d
            matrix[j, i] = d
    
    return pd.DataFrame(matrix, index=obj_names, columns=obj_names)


def parameter_dispersion_timeseries(
    panel: pd.DataFrame,
    obj_pairs: List[Tuple[str, str]],
    param_cols: List[str] = None,
) -> pd.DataFrame:
    """
    Compute dispersion time series for specified objective pairs.
    
    Args:
        panel: DataFrame with columns [date, objective, kappa, theta, sigma_v, rho, v0]
        obj_pairs: list of (obj_name_j, obj_name_k) pairs
        
    Returns:
        DataFrame with date and dispersion columns for each pair
    """
    if param_cols is None:
        param_cols = ["kappa", "theta", "sigma_v", "rho", "v0"]
    
    results = []
    dates = panel["date"].unique()
    
    for date in sorted(dates):
        day_data = panel[panel["date"] == date]
        row = {"date": date}
        
        for obj_j, obj_k in obj_pairs:
            row_j = day_data[day_data["objective"] == obj_j]
            row_k = day_data[day_data["objective"] == obj_k]
            
            if row_j.empty or row_k.empty:
                row[f"D_{obj_j}_vs_{obj_k}"] = np.nan
                continue
            
            theta_j = row_j[param_cols].values[0]
            theta_k = row_k[param_cols].values[0]
            row[f"D_{obj_j}_vs_{obj_k}"] = parameter_dispersion(theta_j, theta_k)
        
        results.append(row)
    
    return pd.DataFrame(results)


# =========================================================================
# 2. Diebold-Mariano Test
# =========================================================================

def diebold_mariano_test(
    loss_j: np.ndarray,
    loss_k: np.ndarray,
    h: int = 1,
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """
    Diebold-Mariano (1995) test for equal predictive ability.
    
    Tests H0: E[d_t] = 0 where d_t = L_t^(j) - L_t^(k).
    
    Uses Newey-West HAC variance estimator for serial correlation.
    
    Args:
        loss_j, loss_k: loss series from two competing objectives
        h: forecast horizon (for HAC truncation lag = h-1)
        alternative: "two-sided", "less" (j better), "greater" (k better)
        
    Returns:
        dict with DM statistic, p-value, mean loss differential
    """
    d = np.asarray(loss_j) - np.asarray(loss_k)
    d = d[np.isfinite(d)]
    T = len(d)
    
    if T < 10:
        return {"dm_stat": np.nan, "p_value": np.nan, "mean_d": np.nan, "n_obs": T}
    
    d_bar = np.mean(d)
    
    # Newey-West HAC variance estimator
    # Bandwidth = h - 1 for h-step-ahead forecasts (here h=1 typically)
    bandwidth = max(h - 1, 0)
    
    # Autocovariance at lag 0
    gamma_0 = np.mean((d - d_bar)**2)
    
    # Add autocovariance terms with Bartlett kernel
    var_d = gamma_0
    for lag in range(1, bandwidth + 1):
        gamma_lag = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        weight = 1.0 - lag / (bandwidth + 1)  # Bartlett kernel
        var_d += 2 * weight * gamma_lag
    
    # DM statistic
    se_d = np.sqrt(max(var_d / T, 1e-16))
    dm_stat = d_bar / se_d
    
    # P-value
    if alternative == "two-sided":
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    elif alternative == "less":  # H1: j is better (d < 0)
        p_value = stats.norm.cdf(dm_stat)
    elif alternative == "greater":  # H1: k is better (d > 0)
        p_value = 1 - stats.norm.cdf(dm_stat)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")
    
    return {
        "dm_stat": float(dm_stat),
        "p_value": float(p_value),
        "mean_d": float(d_bar),
        "se_d": float(se_d),
        "n_obs": T,
    }


def pairwise_dm_tests(
    loss_panel: pd.DataFrame,
    objective_names: List[str],
    loss_col: str = "sse",
) -> pd.DataFrame:
    """
    Run pairwise DM tests across all objective pairs.
    
    Args:
        loss_panel: DataFrame with columns [date, objective, loss_col]
        objective_names: list of objective names to compare
        
    Returns:
        DataFrame with all pairwise test results
    """
    results = []
    
    for i, obj_j in enumerate(objective_names):
        for j, obj_k in enumerate(objective_names):
            if i >= j:
                continue
            
            loss_j = loss_panel[loss_panel["objective"] == obj_j].sort_values("date")[loss_col].values
            loss_k = loss_panel[loss_panel["objective"] == obj_k].sort_values("date")[loss_col].values
            
            # Align by length (should be same if panel is balanced)
            min_len = min(len(loss_j), len(loss_k))
            if min_len < 10:
                continue
            
            dm = diebold_mariano_test(loss_j[:min_len], loss_k[:min_len])
            dm["obj_j"] = obj_j
            dm["obj_k"] = obj_k
            dm["significant_5pct"] = dm["p_value"] < 0.05
            results.append(dm)
    
    return pd.DataFrame(results)


# =========================================================================
# 3. Feller Condition Tracking
# =========================================================================

def feller_condition_stats(
    panel: pd.DataFrame,
    param_cols: Dict[str, str] = None,
) -> pd.DataFrame:
    """
    Track Feller condition 2*kappa*theta > sigma_v^2 across calibration results.
    
    Args:
        panel: DataFrame with columns for kappa, theta, sigma_v
        param_cols: mapping of parameter names to column names
        
    Returns:
        DataFrame with Feller ratio and violation flag per row
    """
    if param_cols is None:
        param_cols = {"kappa": "kappa", "theta": "theta_param", "sigma_v": "sigma_v"}
    
    kappa = panel[param_cols["kappa"]].values
    theta_val = panel[param_cols["theta"]].values
    sigma_v = panel[param_cols["sigma_v"]].values
    
    feller_lhs = 2.0 * kappa * theta_val
    feller_rhs = sigma_v**2
    
    result = panel.copy()
    result["feller_ratio"] = feller_lhs / np.maximum(feller_rhs, 1e-12)
    result["feller_satisfied"] = feller_lhs > feller_rhs
    
    return result


def feller_violation_summary(panel: pd.DataFrame) -> Dict[str, float]:
    """
    Summary statistics for Feller condition violations.
    """
    if "feller_satisfied" not in panel.columns:
        panel = feller_condition_stats(panel)
    
    n_total = len(panel)
    n_violated = int((~panel["feller_satisfied"]).sum())
    
    return {
        "n_total": n_total,
        "n_violated": n_violated,
        "violation_rate": n_violated / max(n_total, 1),
        "mean_feller_ratio": float(panel["feller_ratio"].mean()),
        "median_feller_ratio": float(panel["feller_ratio"].median()),
        "min_feller_ratio": float(panel["feller_ratio"].min()),
    }


# =========================================================================
# 4. Information Matrix Conditioning
# =========================================================================

def jacobian_condition_number(jacobian: np.ndarray) -> float:
    """
    Compute condition number kappa(J^T J) of the Gauss-Newton Hessian.
    
    Large kappa indicates parameter non-identifiability:
    the loss landscape is nearly flat in some direction.
    
    Args:
        jacobian: (N, 5) Jacobian matrix
        
    Returns:
        condition number (ratio of largest to smallest singular value squared)
    """
    try:
        sv = np.linalg.svd(jacobian, compute_uv=False)
        if sv[-1] < 1e-15:
            return np.inf
        return float((sv[0] / sv[-1])**2)
    except np.linalg.LinAlgError:
        return np.inf


def identifiability_analysis(
    jacobian: np.ndarray,
    param_names: List[str] = None,
) -> Dict[str, float]:
    """
    Analyze parameter identifiability from the Jacobian.
    
    Returns singular values and the parameter direction
    corresponding to the weakest identification.
    """
    if param_names is None:
        param_names = ["kappa", "theta", "sigma_v", "rho", "v0"]
    
    try:
        U, sv, Vt = np.linalg.svd(jacobian, full_matrices=False)
    except np.linalg.LinAlgError:
        return {"condition_number": np.inf, "singular_values": [np.nan] * 5}
    
    result = {
        "condition_number": float((sv[0] / max(sv[-1], 1e-15))**2),
        "singular_values": sv.tolist(),
    }
    
    # Weakest direction = last row of V^T
    weakest_dir = Vt[-1, :]
    for i, name in enumerate(param_names):
        result[f"weakest_loading_{name}"] = float(weakest_dir[i])
    
    # Strongest direction
    strongest_dir = Vt[0, :]
    for i, name in enumerate(param_names):
        result[f"strongest_loading_{name}"] = float(strongest_dir[i])
    
    return result


# =========================================================================
# 5. Regime-Conditioned Summary Statistics
# =========================================================================

def regime_conditioned_summary(
    panel: pd.DataFrame,
    regime_col: str = "vol_regime",
    param_cols: List[str] = None,
) -> pd.DataFrame:
    """
    Compute summary statistics for calibrated parameters conditioned on regime.
    
    Args:
        panel: calibration results with regime labels
        regime_col: column containing regime classification
        param_cols: parameter columns to summarize
        
    Returns:
        DataFrame with mean, std, median by regime and objective
    """
    if param_cols is None:
        param_cols = ["kappa", "theta_param", "sigma_v", "rho", "v0"]
    
    available_cols = [c for c in param_cols if c in panel.columns]
    
    group_cols = [regime_col]
    if "objective" in panel.columns:
        group_cols.append("objective")
    
    agg_dict = {}
    for col in available_cols:
        agg_dict[f"{col}_mean"] = (col, "mean")
        agg_dict[f"{col}_std"] = (col, "std")
        agg_dict[f"{col}_median"] = (col, "median")
    agg_dict["n_days"] = (available_cols[0], "count")
    
    return panel.groupby(group_cols).agg(**agg_dict).reset_index()


def compute_all_statistics(
    calibration_results: pd.DataFrame,
    regime_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """
    Master function: compute ALL statistical analyses for the research paper.
    
    Args:
        calibration_results: full panel with columns
            [date, objective, kappa, theta_param, sigma_v, rho, v0, loss, ...]
        regime_panel: optional regime labels (merged if provided)
        
    Returns:
        dict with all analysis outputs
    """
    results = {}
    
    # 1. Feller condition
    results["feller"] = feller_violation_summary(
        feller_condition_stats(calibration_results)
    )
    
    # 2. Pairwise DM tests (if multiple objectives)
    objectives = calibration_results["objective"].unique()
    if len(objectives) > 1:
        results["dm_tests"] = pairwise_dm_tests(
            calibration_results, list(objectives), loss_col="loss"
        )
    
    # 3. Parameter dispersion time series
    if len(objectives) > 1:
        pairs = []
        obj_list = sorted(objectives)
        for i in range(len(obj_list)):
            for j in range(i + 1, len(obj_list)):
                pairs.append((obj_list[i], obj_list[j]))
        results["dispersion"] = parameter_dispersion_timeseries(
            calibration_results, pairs
        )
    
    # 4. Regime-conditioned summary
    if regime_panel is not None:
        merged = calibration_results.merge(
            regime_panel[["date", "vol_regime", "trend_regime"]],
            on="date", how="left"
        )
        results["regime_summary"] = regime_conditioned_summary(merged)
    
    return results
