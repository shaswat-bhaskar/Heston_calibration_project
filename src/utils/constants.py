"""
Model parameter bounds, defaults, and mathematical checks for Heston Stochastic Volatility.
"""

from typing import Tuple, NamedTuple
import numpy as np


class HestonParams(NamedTuple):
    """
    Standard parameter vector:
    kappa:    mean reversion speed (> 0)
    theta:    long-term mean variance (> 0)
    sigma_v:  volatility of variance (> 0)
    rho:      correlation between price and variance shocks in [-1, 1]
    v0:       initial/spot variance (> 0)
    """
    kappa: float
    theta: float
    sigma_v: float
    rho: float
    v0: float

    def to_array(self) -> np.ndarray:
        return np.array([self.kappa, self.theta, self.sigma_v, self.rho, self.v0], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "HestonParams":
        return cls(
            kappa=float(arr[0]),
            theta=float(arr[1]),
            sigma_v=float(arr[2]),
            rho=float(arr[3]),
            v0=float(arr[4]),
        )


# Standard parameter bounds in literature (Cui et al. 2017, Crisostomo 2015)
DEFAULT_LOWER_BOUNDS = np.array([0.01, 0.0001, 0.01, -0.999, 0.0001], dtype=np.float64)
DEFAULT_UPPER_BOUNDS = np.array([20.0, 1.5000, 3.00,  0.100, 1.5000], dtype=np.float64)

# Typical default initial guess
DEFAULT_INITIAL_GUESS = np.array([1.5, 0.04, 0.3, -0.7, 0.04], dtype=np.float64)


def check_feller_condition(kappa: float, theta: float, sigma_v: float) -> Tuple[bool, float]:
    """
    Checks the Feller condition 2*kappa*theta > sigma_v^2.
    Returns (is_satisfied, ratio) where ratio = (2*kappa*theta) / (sigma_v^2).
    """
    feller_lhs = 2.0 * kappa * theta
    feller_rhs = sigma_v * sigma_v
    ratio = feller_lhs / max(feller_rhs, 1e-12)
    return (feller_lhs > feller_rhs, ratio)
