"""
Analytical Jacobian of Heston Option Prices via Cui et al. (2017) Factorization.
Computes dC/dTheta for Theta = (kappa, theta, sigma_v, rho, v0) using:
    nabla_phi(u) = phi(u) * h(u)
sharing intermediate evaluations with the characteristic function.
"""

from typing import Tuple, Union
import numpy as np

from src.pricing.heston_cf import heston_cf_albrecher


def heston_cf_and_gradient(
    u: Union[float, np.ndarray],
    S0: float,
    v0: float,
    T: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes characteristic function phi(u) and its 5-element analytical gradient vector
    nabla_phi(u) = phi(u) * h(u) with respect to Theta = (kappa, theta, sigma_v, rho, v0).
    
    Returns:
        phi: array of shape (N,)
        grad_phi: array of shape (N, 5) corresponding to [d/dkappa, d/dtheta, d/dsigma_v, d/drho, d/dv0]
    """
    u_arr = np.asarray(u, dtype=np.complex128)
    i = 1j
    
    # Common intermediate quantities
    xi = kappa - i * rho * sigma_v * u_arr
    u2_iu = u_arr**2 + i * u_arr
    d2 = xi**2 + (sigma_v**2) * u2_iu
    d = np.sqrt(d2)
    d = np.where(np.real(d) < 0, -d, d)  # branch-cut safety
    
    A1 = xi - d
    A2 = xi + d
    g = A1 / A2
    E = np.exp(-d * T)
    
    sigma_v_sq = sigma_v * sigma_v
    
    # Value of CF
    term_log = np.log((1.0 - g * E) / (1.0 - g))
    C = (r - q) * i * u_arr * T + (kappa * theta / sigma_v_sq) * (A1 * T - 2.0 * term_log)
    D = (A1 / sigma_v_sq) * ((1.0 - E) / (1.0 - g * E))
    
    exponent = i * u_arr * np.log(S0) + C + D * v0
    phi = np.exp(exponent)
    
    # 1. d(xi)/dTheta
    dxi_dkappa = 1.0
    dxi_dtheta = 0.0
    dxi_dsigma = -i * rho * u_arr
    dxi_drho   = -i * sigma_v * u_arr
    
    # 2. d(d)/dTheta
    # d = sqrt(xi^2 + sigma_v^2 * (u^2 + i*u))
    dd_dkappa = (xi * dxi_dkappa) / d
    dd_dtheta = 0.0
    dd_dsigma = (xi * dxi_dsigma + sigma_v * u2_iu) / d
    dd_drho   = (xi * dxi_drho) / d
    
    # 3. dA1/dTheta and dA2/dTheta
    dA1_dkappa = dxi_dkappa - dd_dkappa
    dA1_dsigma = dxi_dsigma - dd_dsigma
    dA1_drho   = dxi_drho   - dd_drho
    
    dA2_dkappa = dxi_dkappa + dd_dkappa
    dA2_dsigma = dxi_dsigma + dd_dsigma
    dA2_drho   = dxi_drho   + dd_drho
    
    # 4. dg/dTheta = (dA1*A2 - A1*dA2) / A2^2
    A2_sq = A2**2
    dg_dkappa = (dA1_dkappa * A2 - A1 * dA2_dkappa) / A2_sq
    dg_dsigma = (dA1_dsigma * A2 - A1 * dA2_dsigma) / A2_sq
    dg_drho   = (dA1_drho   * A2 - A1 * dA2_drho)   / A2_sq
    
    # 5. dE/dTheta = -T * dd * E
    dE_dkappa = -T * dd_dkappa * E
    dE_dsigma = -T * dd_dsigma * E
    dE_drho   = -T * dd_drho   * E
    
    # Helper to compute dD/dTheta and dC/dTheta
    denom_gE = 1.0 - g * E
    denom_g = 1.0 - g
    
    # Derivative of (1-E)/(1-gE)
    # let F = (1-E)/(1-gE), dF = [ -dE(1-gE) - (1-E)(-dg*E - g*dE) ] / (1-gE)^2
    def get_dD(dA1, dg, dE, is_sigma=False):
        dF = (-dE * denom_gE - (1.0 - E) * (-dg * E - g * dE)) / (denom_gE**2)
        if not is_sigma:
            return (dA1 * ((1.0 - E) / denom_gE) + A1 * dF) / sigma_v_sq
        else:
            # -2/sigma_v^3 * A1 * F + 1/sigma_v^2 * (dA1*F + A1*dF)
            return (-2.0 / (sigma_v_sq * sigma_v)) * A1 * ((1.0 - E) / denom_gE) + (dA1 * ((1.0 - E) / denom_gE) + A1 * dF) / sigma_v_sq
            
    # Derivative of C:
    # d[ln((1-gE)/(1-g))] = (-dg*E - g*dE)/(1-gE) + dg/(1-g)
    def get_dC(dA1, dg, dE, param_name):
        d_term_log = (-dg * E - g * dE) / denom_gE + dg / denom_g
        bracket = A1 * T - 2.0 * term_log
        d_bracket = dA1 * T - 2.0 * d_term_log
        
        if param_name == "kappa":
            return (theta / sigma_v_sq) * bracket + (kappa * theta / sigma_v_sq) * d_bracket
        elif param_name == "theta":
            return (kappa / sigma_v_sq) * bracket
        elif param_name == "sigma_v":
            return (-2.0 * kappa * theta / (sigma_v_sq * sigma_v)) * bracket + (kappa * theta / sigma_v_sq) * d_bracket
        elif param_name == "rho":
            return (kappa * theta / sigma_v_sq) * d_bracket
        else:
            return np.zeros_like(u_arr)
            
    dD_dkappa = get_dD(dA1_dkappa, dg_dkappa, dE_dkappa, is_sigma=False)
    dD_dtheta = np.zeros_like(u_arr)
    dD_dsigma = get_dD(dA1_dsigma, dg_dsigma, dE_dsigma, is_sigma=True)
    dD_drho   = get_dD(dA1_drho,   dg_drho,   dE_drho,   is_sigma=False)
    dD_dv0    = np.zeros_like(u_arr)
    
    dC_dkappa = get_dC(dA1_dkappa, dg_dkappa, dE_dkappa, "kappa")
    dC_dtheta = get_dC(0.0, 0.0, 0.0, "theta")
    dC_dsigma = get_dC(dA1_dsigma, dg_dsigma, dE_dsigma, "sigma_v")
    dC_drho   = get_dC(dA1_drho,   dg_drho,   dE_drho,   "rho")
    dC_dv0    = np.zeros_like(u_arr)
    
    # Factor h_j = dC/dtheta_j + dD/dtheta_j * v0 + D * (dv0/dtheta_j)
    h_kappa = dC_dkappa + dD_dkappa * v0
    h_theta = dC_dtheta + dD_dtheta * v0
    h_sigma = dC_dsigma + dD_dsigma * v0
    h_rho   = dC_drho   + dD_drho   * v0
    h_v0    = D  # since dC/dv0=0, dD/dv0=0, dv0/dv0=1
    
    # Stack gradients: shape (N, 5)
    h_matrix = np.column_stack([h_kappa, h_theta, h_sigma, h_rho, h_v0])  # (N, 5)
    grad_phi = phi[:, None] * h_matrix  # (N, 5)
    
    return phi, grad_phi


def heston_price_and_jacobian(
    S0: float,
    K: Union[float, np.ndarray],
    T: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    is_call: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simultaneously computes model option prices C_i and analytical Jacobian J_ij = dC_i / dTheta_j
    for an array of strikes K at maturity T.
    
    Returns:
        prices: array of shape (M,)
        jacobian: array of shape (M, 5)
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=np.float64))
    M = len(K_arr)
    lnK = np.log(K_arr)
    i = 1j
    
    u = nodes
    w = weights
    
    # 1. Evaluate phi(u) and grad_phi(u)
    phi_u, grad_phi_u = heston_cf_and_gradient(u, S0, v0, T, r, q, kappa, theta, sigma_v, rho)  # (N,), (N, 5)
    
    # 2. Evaluate phi(u - i) and grad_phi(u - i) for share measure
    phi_u_minus_i, grad_phi_u_minus_i = heston_cf_and_gradient(u - i, S0, v0, T, r, q, kappa, theta, sigma_v, rho)  # (N,), (N, 5)
    
    # Broadcasting: (M, N)
    exp_i_u_lnK = np.exp(-i * np.outer(lnK, u))  # (M, N)
    denom1 = S0 * np.exp((r - q) * T)
    
    # Prices
    integrand2 = (exp_i_u_lnK * phi_u) / (i * u)  # (M, N)
    pi2 = 0.5 + (1.0 / np.pi) * np.sum(np.real(integrand2) * w, axis=1)  # (M,)
    
    integrand1 = (exp_i_u_lnK * phi_u_minus_i) / (i * u * denom1)  # (M, N)
    pi1 = 0.5 + (1.0 / np.pi) * np.sum(np.real(integrand1) * w, axis=1)  # (M,)
    
    call_prices = S0 * np.exp(-q * T) * pi1 - K_arr * np.exp(-r * T) * pi2
    
    # Jacobian: dC/dTheta_j = S0*exp(-q*T) * dPi1/dTheta_j - K*exp(-r*T) * dPi2/dTheta_j
    # dPi2/dTheta_j = 1/pi * int Re[ exp(-i*u*lnK)/(i*u) * dphi(u)/dTheta_j ] du
    # dPi1/dTheta_j = 1/pi * int Re[ exp(-i*u*lnK)/(i*u * denom1) * dphi(u-i)/dTheta_j ] du
    jacobian = np.zeros((M, 5), dtype=np.float64)
    
    disc_S = S0 * np.exp(-q * T)
    disc_K = K_arr * np.exp(-r * T)  # (M,)
    
    for j in range(5):
        # Grad Pi2
        dphi_u_j = grad_phi_u[:, j]  # (N,)
        integrand_pi2_j = (exp_i_u_lnK * dphi_u_j) / (i * u)  # (M, N)
        dpi2_j = (1.0 / np.pi) * np.sum(np.real(integrand_pi2_j) * w, axis=1)  # (M,)
        
        # Grad Pi1
        dphi_u_minus_i_j = grad_phi_u_minus_i[:, j]  # (N,)
        integrand_pi1_j = (exp_i_u_lnK * dphi_u_minus_i_j) / (i * u * denom1)  # (M, N)
        dpi1_j = (1.0 / np.pi) * np.sum(np.real(integrand_pi1_j) * w, axis=1)  # (M,)
        
        jacobian[:, j] = disc_S * dpi1_j - disc_K * dpi2_j
        
    if not is_call:
        # Put price: P = C - S0*exp(-q*T) + K*exp(-r*T)
        # dP/dTheta = dC/dTheta since S0, K, r, q terms are independent of Heston Theta!
        prices = call_prices - disc_S + disc_K
    else:
        prices = call_prices
        
    return prices, jacobian
