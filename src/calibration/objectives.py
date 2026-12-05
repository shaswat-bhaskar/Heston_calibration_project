"""
Four Calibration Objective Functions for the Heston Model.

Implements the four non-redundant weighted nonlinear least-squares families:
  L1: Dollar SSE          -- Bakshi, Cao & Chen (1997); Christoffersen & Jacobs (2004)
  L2: Relative SSE        -- Detlefsen & Hardle (2007); Burkovska et al. (2018)
  L3: Vega-Weighted SSE   -- Mikhailov & Nogel (2003); Guillaume & Schoutens (2012)
  L5: Spread-Weighted SSE -- Cont & Tankov (2004, Ch. 13.2)

Each objective produces a residual vector r(Theta) and exact analytical Jacobian
J(Theta) compatible with the constrained Levenberg-Marquardt solver. Exact implied
volatility residuals are provided separately for evaluation via evaluate_iv_exact().
"""

from typing import Tuple, Optional
from enum import Enum
import numpy as np

from src.pricing.heston_jacobian import heston_price_and_jacobian
from src.utils.quadrature import get_gauss_legendre_nodes_weights


class ObjectiveType(Enum):
    """The four non-redundant calibration objective families."""
    DOLLAR_SSE = "L1_dollar"
    RELATIVE_SSE = "L2_relative"
    VEGA_WEIGHTED = "L3_vega"
    SPREAD_WEIGHTED = "L5_spread"


def _bs_vega(S0, K, tau, r, q, sigma):
    """
    Black-Scholes vega: dC/d(sigma) = S0 * exp(-q*tau) * phi(d1) * sqrt(tau).
    Used for vega-weighted and IV-MSE objectives.
    """
    from scipy.stats import norm
    if tau <= 1e-10 or sigma <= 1e-10:
        return 1e-8  # avoid division by zero
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    vega = S0 * np.exp(-q * tau) * norm.pdf(d1) * sqrt_tau
    return max(vega, 1e-8)  # floor to avoid division by zero


def _bs_iv_from_price(price, S0, K, tau, r, q, is_call, tol=1e-6, max_iter=50):
    """
    Invert Black-Scholes to get implied volatility from a model price.
    Uses Brent's method (bisection fallback).
    """
    from scipy.stats import norm
    
    if tau <= 1e-10 or price <= 0:
        return 0.0
    
    def bs_price(sigma):
        if sigma <= 0:
            return 0.0
        sqrt_tau = np.sqrt(tau)
        d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
        d2 = d1 - sigma * sqrt_tau
        if is_call:
            return S0 * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
        else:
            return K * np.exp(-r * tau) * norm.cdf(-d2) - S0 * np.exp(-q * tau) * norm.cdf(-d1)
    
    # Bisection on [0.01, 5.0]
    lo, hi = 0.01, 5.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if bs_price(mid) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


class MultiObjectiveCalibration:
    """
    Manages market option data and evaluates residuals + Jacobian under
    any of the four objective functions:

    L1 (Dollar):    r_i = C_model - C_mkt
                    J_i = dC/dTheta

    L2 (Relative):  r_i = (C_model - C_mkt) / max(|C_mkt|, 0.01)
                    J_i = (1 / denom_i) * dC/dTheta

    L3 (Vega):      r_i = (C_model - C_mkt) / max(vega_i, 1e-6)
                    J_i = (1 / vega_i) * dC/dTheta

    L5 (Spread):    r_i = (C_model - C_mkt) / max(spread_i, 0.01)
                    J_i = (1 / spread_i) * dC/dTheta
    """
    
    def __init__(
        self,
        S0: float,
        strikes: np.ndarray,
        maturities: np.ndarray,
        market_prices: np.ndarray,
        rates: np.ndarray,
        dividends: np.ndarray,
        is_call: np.ndarray,
        market_ivs: Optional[np.ndarray] = None,
        market_vegas: Optional[np.ndarray] = None,
        bid_ask_spreads: Optional[np.ndarray] = None,
        n_quad: int = 64,
    ):
        self.S0 = float(S0)
        self.strikes = np.asarray(strikes, dtype=np.float64)
        self.maturities = np.asarray(maturities, dtype=np.float64)
        self.market_prices = np.asarray(market_prices, dtype=np.float64)
        self.rates = np.asarray(rates, dtype=np.float64)
        self.dividends = np.asarray(dividends, dtype=np.float64)
        self.is_call = np.asarray(is_call, dtype=bool)
        
        self.N = len(self.strikes)
        
        # Market implied vols (for L4)
        if market_ivs is not None:
            self.market_ivs = np.asarray(market_ivs, dtype=np.float64)
        else:
            self.market_ivs = None
        
        # Market vegas (for L3, L4) — precomputed from market IV
        if market_vegas is not None:
            self.market_vegas = np.asarray(market_vegas, dtype=np.float64)
        else:
            # Compute from market IVs if available
            self.market_vegas = np.ones(self.N, dtype=np.float64)
            if self.market_ivs is not None:
                for i in range(self.N):
                    self.market_vegas[i] = _bs_vega(
                        self.S0, self.strikes[i], self.maturities[i],
                        self.rates[i], self.dividends[i], self.market_ivs[i]
                    )
        
        # Bid-ask spreads (for L5)
        if bid_ask_spreads is not None:
            self.bid_ask_spreads = np.maximum(
                np.asarray(bid_ask_spreads, dtype=np.float64), 0.01
            )
        else:
            self.bid_ask_spreads = np.ones(self.N, dtype=np.float64)
        
        # Group by maturity for vectorized pricing
        self.unique_maturities = np.unique(self.maturities)
        self.maturity_groups = {}
        for T in self.unique_maturities:
            idx = np.where(self.maturities == T)[0]
            self.maturity_groups[T] = idx
        
        # Quadrature nodes
        self.nodes, self.quad_weights = get_gauss_legendre_nodes_weights(
            n_quad, a=1e-4, b=150.0
        )
    
    def _compute_model_prices_and_jacobian(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute model prices and Jacobian for ALL options.
        Shared across all four calibration objectives.
        """
        kappa, theta_val, sigma_v, rho, v0 = theta
        
        model_prices = np.zeros(self.N, dtype=np.float64)
        jacobian = np.zeros((self.N, 5), dtype=np.float64)
        
        for T, idx in self.maturity_groups.items():
            K_subset = self.strikes[idx]
            r_val = self.rates[idx[0]]
            q_val = self.dividends[idx[0]]
            
            # Always evaluate as calls first
            call_p, jac_subset = heston_price_and_jacobian(
                self.S0, K_subset, T, r_val, q_val,
                kappa, theta_val, sigma_v, rho, v0,
                self.nodes, self.quad_weights, is_call=True
            )
            
            # Put-call parity for puts: P = C - S*exp(-qT) + K*exp(-rT)
            # dP/dTheta = dC/dTheta (parity terms are Theta-independent)
            model_p = call_p.copy()
            put_mask = ~self.is_call[idx]
            if np.any(put_mask):
                disc_S = self.S0 * np.exp(-q_val * T)
                disc_K = K_subset[put_mask] * np.exp(-r_val * T)
                model_p[put_mask] = call_p[put_mask] - disc_S + disc_K
            
            model_prices[idx] = model_p
            jacobian[idx, :] = jac_subset
        
        return model_prices, jacobian
    
    def evaluate(
        self,
        theta: np.ndarray,
        objective_type: ObjectiveType = ObjectiveType.DOLLAR_SSE,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Evaluate residuals r(theta) and Jacobian J(theta) under the specified objective.
        
        Returns:
            residuals: shape (N,)
            jacobian: shape (N, 5)
            loss: 0.5 * sum(r^2)
        """
        model_prices, raw_jacobian = self._compute_model_prices_and_jacobian(theta)
        price_errors = model_prices - self.market_prices  # C_model - C_mkt
        
        if objective_type == ObjectiveType.DOLLAR_SSE:
            # L1: r_i = C_model - C_mkt
            residuals = price_errors
            jacobian = raw_jacobian
        
        elif objective_type == ObjectiveType.RELATIVE_SSE:
            # L2: r_i = (C_model - C_mkt) / C_mkt
            denom = np.maximum(np.abs(self.market_prices), 0.01)
            residuals = price_errors / denom
            jacobian = raw_jacobian / denom[:, None]
        
        elif objective_type == ObjectiveType.VEGA_WEIGHTED:
            # L3: r_i = (C_model - C_mkt) / vega_i
            # First-order equivalent to IV error: Mikhailov & Nogel (2003)
            vega = np.maximum(self.market_vegas, 1e-6)
            residuals = price_errors / vega
            jacobian = raw_jacobian / vega[:, None]
        
        elif objective_type == ObjectiveType.SPREAD_WEIGHTED:
            # L5: r_i = (C_model - C_mkt) / spread_i
            # Inverse-spread weighting reflecting market liquidity
            spread = np.maximum(self.bid_ask_spreads, 0.01)
            residuals = price_errors / spread
            jacobian = raw_jacobian / spread[:, None]
        
        else:
            raise ValueError(f"Unknown objective type: {objective_type}")
        
        loss = 0.5 * float(np.sum(residuals**2))
        return residuals, jacobian, loss
    
    def evaluate_iv_exact(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Exact IV-MSE: numerically invert BS for each model price.
        Returns (iv_residuals, iv_loss) — no Jacobian (use for diagnostics only).
        """
        if self.market_ivs is None:
            raise ValueError("Market IVs required for exact IV evaluation")
        
        model_prices, _ = self._compute_model_prices_and_jacobian(theta)
        
        model_ivs = np.zeros(self.N)
        for i in range(self.N):
            model_ivs[i] = _bs_iv_from_price(
                max(model_prices[i], 1e-8),
                self.S0, self.strikes[i], self.maturities[i],
                self.rates[i], self.dividends[i], bool(self.is_call[i])
            )
        
        iv_residuals = model_ivs - self.market_ivs
        iv_loss = 0.5 * float(np.sum(iv_residuals**2))
        return iv_residuals, iv_loss
