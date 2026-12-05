"""
Numerical quadrature nodes and weights for Fourier-inversion option pricing.
Supports Gauss-Laguerre (semi-infinite domain [0, inf) with weight e^-x)
and Gauss-Legendre (truncated interval [0, u_max]).
"""

from typing import Tuple
import numpy as np
from scipy.special import roots_laguerre, roots_legendre


def get_gauss_laguerre_nodes_weights(n: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns roots (nodes) x_k and weights w_k for Gauss-Laguerre quadrature of degree n.
    For integral: int_0^inf f(u) du = int_0^inf (f(u) e^u) e^-u du approx sum_k w_k f(x_k) e^{x_k}.
    Pre-scales weights by exp(x_k) so that:
        int_0^inf f(u) du approx sum_k (w_k * exp(x_k)) * f(x_k).
    Returns (nodes, transformed_weights).
    """
    x, w = roots_laguerre(n)
    # transformed weights for direct integration of f(u):
    w_direct = w * np.exp(x)
    return x.astype(np.float64), w_direct.astype(np.float64)


def get_gauss_legendre_nodes_weights(n: int = 64, a: float = 1e-6, b: float = 100.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns roots x_k and weights w_k mapped to interval [a, b] for Gauss-Legendre quadrature.
    """
    x_std, w_std = roots_legendre(n)
    # Map [-1, 1] to [a, b]
    x = 0.5 * (b - a) * x_std + 0.5 * (b + a)
    w = 0.5 * (b - a) * w_std
    return x.astype(np.float64), w.astype(np.float64)
