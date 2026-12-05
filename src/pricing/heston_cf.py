"""
Heston Characteristic Function — Albrecher et al. (2007) Formulation (phi_2).
Guaranteed continuous across the branch cut of the complex logarithm for all u in R.
"""

from typing import Tuple, Union
import numpy as np


def heston_cf_albrecher(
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
) -> np.ndarray:
    """
    Computes the stable characteristic function phi_2(u) of ln(S_T) under the risk-neutral measure.
    
    phi(u) = E[ exp(i * u * ln(S_T)) | S0, v0 ]
    
    Parameters:
        u: evaluation frequencies (scalar or 1D array)
        S0: initial underlying asset spot price
        v0: initial variance
        T: time to maturity in years
        r: risk-free interest rate
        q: dividend yield
        kappa: mean-reversion speed
        theta: long-run variance
        sigma_v: volatility of variance
        rho: correlation between Brownian motions
    
    Returns:
        phi: complex characteristic function values with shape matching u
    """
    u_arr = np.asarray(u, dtype=np.complex128)
    i = 1j
    
    # xi = kappa - i * rho * sigma_v * u
    xi = kappa - i * rho * sigma_v * u_arr
    
    # d = sqrt(xi^2 + sigma_v^2 * (u^2 + i * u)) with Re(d) > 0
    d2 = xi**2 + (sigma_v**2) * (u_arr**2 + i * u_arr)
    d = np.sqrt(d2)
    
    # Ensure Re(d) >= 0 — Albrecher formulation requires this for |g*exp(-dT)| < 1
    d = np.where(np.real(d) < 0, -d, d)
    # A1 = xi - d, A2 = xi + d
    A1 = xi - d
    A2 = xi + d
    
    # g = (xi - d) / (xi + d) = A1 / A2
    g = A1 / A2
    
    # exp(-d * T) is strictly bounded |exp(-d*T)| <= 1 since Re(d) > 0
    exp_neg_dT = np.exp(-d * T)
    
    # D(u, T) = (A1 / sigma_v^2) * ( (1 - exp(-dT)) / (1 - g * exp(-dT)) )
    sigma_v_sq = sigma_v * sigma_v
    D = (A1 / sigma_v_sq) * ((1.0 - exp_neg_dT) / (1.0 - g * exp_neg_dT))
    
    # C(u, T) = (r - q) * i * u * T + (kappa * theta / sigma_v^2) * [ A1 * T - 2 * ln( (1 - g * exp(-dT)) / (1 - g) ) ]
    # Note: (1 - g * exp(-dT)) / (1 - g) = (A2 - A1 * exp(-dT)) / (2 * d)
    term_log = np.log((1.0 - g * exp_neg_dT) / (1.0 - g))
    C = (r - q) * i * u_arr * T + (kappa * theta / sigma_v_sq) * (A1 * T - 2.0 * term_log)
    
    # Total exponent
    exponent = i * u_arr * np.log(S0) + C + D * v0
    phi = np.exp(exponent)
    
    return phi
