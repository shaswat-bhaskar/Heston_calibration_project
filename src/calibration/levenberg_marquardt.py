"""
Levenberg-Marquardt Optimizer with Analytical Jacobian for Heston Calibration.
Implements trust-region damping, box constraints projection, and gain-ratio step acceptance.
"""

from typing import Tuple, NamedTuple, Protocol
import numpy as np

from src.utils.constants import DEFAULT_LOWER_BOUNDS, DEFAULT_UPPER_BOUNDS


class SupportsObjective(Protocol):
    """Protocol for any calibration objective callable by the LM solver."""

    def evaluate(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        ...


class LMResult(NamedTuple):
    optimal_theta: np.ndarray
    loss: float
    iterations: int
    converged: bool
    message: str
    gradient_norm: float
    residuals: np.ndarray
    jacobian: np.ndarray


def levenberg_marquardt(
    objective: SupportsObjective,
    theta_init: np.ndarray,
    lower_bounds: np.ndarray = DEFAULT_LOWER_BOUNDS,
    upper_bounds: np.ndarray = DEFAULT_UPPER_BOUNDS,
    max_iter: int = 50,
    tol_grad: float = 1e-5,
    tol_step: float = 1e-6,
    lambda_init: float = 1e-2,
    nu: float = 2.0,
) -> LMResult:
    """
    Solves min_Theta 0.5 * ||r(Theta)||^2 using Levenberg-Marquardt with exact analytical Jacobian.
    
    Parameters:
        objective: object implementing .evaluate(theta) -> (residuals, jacobian, loss)
        theta_init: initial parameter vector [kappa, theta, sigma_v, rho, v0]
        lower_bounds: lower bounds array
        upper_bounds: upper bounds array
        max_iter: maximum iterations
        tol_grad: gradient norm tolerance
        tol_step: step size tolerance
        lambda_init: initial Marquardt damping factor
        nu: damping scale factor
        
    Returns:
        LMResult with optimal parameters and convergence statistics
    """
    theta = np.clip(np.asarray(theta_init, dtype=np.float64), lower_bounds, upper_bounds)
    lam = float(lambda_init)
    
    # Initial evaluation
    r, J, f_curr = objective.evaluate(theta)
    g = J.T @ r  # gradient: J^T * r
    
    converged = False
    message = "Maximum iterations reached"
    it = 0  # guard against max_iter=0
    
    for it in range(1, max_iter + 1):
        g_norm = float(np.max(np.abs(g)))
        if g_norm < tol_grad:
            converged = True
            message = f"Converged: gradient norm {g_norm:.2e} < {tol_grad:.2e}"
            break
            
        # Gauss-Newton approximate Hessian: H = J^T * J
        H = J.T @ J
        
        # Marquardt (1963) damping: (H + lam * diag(H)) * delta = -g
        # with tiny identity for rank insurance only
        diag_H = np.diag(np.maximum(np.diag(H), 1e-12))
        A = H + lam * diag_H + 1e-10 * np.eye(5)
        
        try:
            delta = np.linalg.solve(A, -g)
        except np.linalg.LinAlgError:
            # Fallback to pseudoinverse if singular
            delta = np.linalg.pinv(A) @ (-g)
            
        step_norm = float(np.linalg.norm(delta))
        if step_norm < tol_step:
            converged = True
            message = f"Converged: step norm {step_norm:.2e} < {tol_step:.2e}"
            break
            
        # Trial point with boundary projection
        theta_trial = np.clip(theta + delta, lower_bounds, upper_bounds)
        actual_delta = theta_trial - theta
        
        # Evaluate trial point
        r_trial, J_trial, f_trial = objective.evaluate(theta_trial)
        
        # Predicted reduction: L(0) - L(delta) = -g^T delta - 0.5 * delta^T H delta
        pred_red = -float(g.T @ actual_delta) - 0.5 * float(actual_delta.T @ H @ actual_delta)
        actual_red = f_curr - f_trial
        
        if pred_red > 1e-12:
            rho_gain = actual_red / pred_red
        else:
            rho_gain = -1.0
            
        if rho_gain > 0.1:  # Nocedal & Wright (2006) recommend > 0.25; 0.1 is lenient
            # Step accepted
            theta = theta_trial
            r = r_trial
            J = J_trial
            f_curr = f_trial
            g = J.T @ r
            
            # Decrease damping
            lam = max(lam / 3.0, 1e-7)
            nu = 2.0
        else:
            # Step rejected: increase damping
            lam = min(lam * nu, 1e6)
            nu = 2.0 * nu
            
    final_g_norm = float(np.max(np.abs(g)))
    return LMResult(
        optimal_theta=theta,
        loss=f_curr,
        iterations=it,
        converged=converged,
        message=message,
        gradient_norm=final_g_norm,
        residuals=r,
        jacobian=J,
    )
