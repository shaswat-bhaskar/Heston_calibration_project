"""
Heston European option pricing via Fourier inversion.
Supports both high-accuracy adaptive quadrature and fast fixed Gauss-Laguerre quadrature.
"""

from typing import Union, Tuple
import numpy as np
from scipy.integrate import quad

from src.pricing.heston_cf import heston_cf_albrecher
from src.utils.quadrature import get_gauss_laguerre_nodes_weights, get_gauss_legendre_nodes_weights


def heston_price_quad(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
    is_call: bool = True,
    u_max: float = 200.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-8,
) -> float:
    """
    Computes European option price using adaptive scipy quad integration of Heston Pi1 and Pi2.
    """
    lnK = np.log(K)
    i = 1j
    
    # Integrand for Pi2: Re[ exp(-i*u*lnK) * phi(u) / (i*u) ]
    def integrand_pi2(u: float) -> float:
        if u < 1e-12:
            return 0.0
        cf = heston_cf_albrecher(u, S0, v0, T, r, q, kappa, theta, sigma_v, rho)
        val = np.exp(-i * u * lnK) * cf / (i * u)
        return float(np.real(val))
    
    # Integrand for Pi1: Re[ exp(-i*u*lnK) * phi(u - i) / (i*u * S0 * exp((r-q)*T)) ]
    denom1 = S0 * np.exp((r - q) * T)
    def integrand_pi1(u: float) -> float:
        if u < 1e-12:
            return 0.0
        cf = heston_cf_albrecher(u - i, S0, v0, T, r, q, kappa, theta, sigma_v, rho)
        val = (np.exp(-i * u * lnK) * cf / (i * u)) / denom1
        return float(np.real(val))
    
    int_pi2, _ = quad(integrand_pi2, 1e-8, u_max, epsabs=epsabs, epsrel=epsrel, limit=200)
    int_pi1, _ = quad(integrand_pi1, 1e-8, u_max, epsabs=epsabs, epsrel=epsrel, limit=200)
    
    pi2 = 0.5 + (1.0 / np.pi) * int_pi2
    pi1 = 0.5 + (1.0 / np.pi) * int_pi1
    
    call_price = S0 * np.exp(-q * T) * pi1 - K * np.exp(-r * T) * pi2
    
    if is_call:
        return float(max(call_price, 0.0))
    else:
        # Put via Put-Call Parity: P = C - S0*exp(-q*T) + K*exp(-r*T)
        put_price = call_price - S0 * np.exp(-q * T) + K * np.exp(-r * T)
        return float(max(put_price, 0.0))


def heston_price_fixed_quad(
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
) -> Union[float, np.ndarray]:
    """
    Fast vectorized option pricer using precomputed quadrature nodes and weights.
    Vectorized across an array of strikes K for a single maturity T.
    """
    K_arr = np.atleast_1d(np.asarray(K, dtype=np.float64))
    lnK = np.log(K_arr)  # shape (M,)
    i = 1j
    
    # nodes u: shape (N,)
    u = nodes
    w = weights
    
    # Evaluate phi(u) and phi(u - i) once across all quadrature nodes
    phi_u = heston_cf_albrecher(u, S0, v0, T, r, q, kappa, theta, sigma_v, rho)  # (N,)
    phi_u_minus_i = heston_cf_albrecher(u - i, S0, v0, T, r, q, kappa, theta, sigma_v, rho)  # (N,)
    
    # Broadcasting: (M, 1) * (1, N) -> (M, N)
    exp_i_u_lnK = np.exp(-i * np.outer(lnK, u))  # (M, N)
    
    # Integrand for Pi2: exp(-i*u*lnK) * phi(u) / (i*u)
    integrand2 = (exp_i_u_lnK * phi_u) / (i * u)  # (M, N)
    int_pi2 = np.sum(np.real(integrand2) * w, axis=1)  # (M,)
    pi2 = 0.5 + (1.0 / np.pi) * int_pi2
    
    # Integrand for Pi1: exp(-i*u*lnK) * phi(u - i) / (i*u * S0*exp((r-q)*T))
    denom1 = S0 * np.exp((r - q) * T)
    integrand1 = (exp_i_u_lnK * phi_u_minus_i) / (i * u * denom1)  # (M, N)
    int_pi1 = np.sum(np.real(integrand1) * w, axis=1)  # (M,)
    pi1 = 0.5 + (1.0 / np.pi) * int_pi1
    
    call_price = S0 * np.exp(-q * T) * pi1 - K_arr * np.exp(-r * T) * pi2
    call_price = np.maximum(call_price, 0.0)
    
    if is_call:
        res = call_price
    else:
        put_price = call_price - S0 * np.exp(-q * T) + K_arr * np.exp(-r * T)
        res = np.maximum(put_price, 0.0)
        
    return res[0] if np.isscalar(K) else res
