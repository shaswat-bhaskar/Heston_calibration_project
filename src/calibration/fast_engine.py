"""
High-Performance Numba-Accelerated Engine for Heston Preprocessing, Pricing,
Analytical Jacobian, CRR De-Americanization, BS IV Inversion, and Common Metrics.

Mathematically identical to src/pricing/heston_cf.py, src/pricing/heston_jacobian.py,
src/preprocessing/deamericanize.py, and src/calibration/objectives.py, with:
  1. Numba-compiled exact CRR binomial tree over all surviving options
     (matching `deamericanize_daily_vectorized` without heuristic skips).
  2. Numba-compiled Heston CF + Cui et al. (2017) analytical Jacobian with
     precomputed exp(-i * u * ln(K)) kernels.
  3. Vectorized/Numba Black-Scholes pricing, Vega, and safeguarded Newton-Brent IV inversion.
  4. Unified common pricing evaluation metrics (Dollar, Relative, IV, Spread-normalized, Coverage).
"""

import numpy as np
from numba import njit
import math

# ---------------------------------------------------------------------------
# 1. Exact Black-Scholes & CRR De-Americanization (Numba)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * 0.7071067811865475)


@njit(cache=True)
def _norm_pdf(x: float) -> float:
    return 0.3989422804014327 * math.exp(-0.5 * x * x)


@njit(cache=True)
def bs_price_scalar(S: float, K: float, tau: float, r: float, q: float, sigma: float, is_call: bool) -> float:
    if tau <= 1e-10 or sigma <= 1e-10:
        disc_S = S * math.exp(-q * tau)
        disc_K = K * math.exp(-r * tau)
        if is_call:
            return max(disc_S - disc_K, 0.0)
        return max(disc_K - disc_S, 0.0)
    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    disc_S = S * math.exp(-q * tau)
    disc_K = K * math.exp(-r * tau)
    if is_call:
        return disc_S * _norm_cdf(d1) - disc_K * _norm_cdf(d2)
    return disc_K * _norm_cdf(-d2) - disc_S * _norm_cdf(-d1)


@njit(cache=True)
def bs_vega_scalar(S: float, K: float, tau: float, r: float, q: float, sigma: float) -> float:
    if tau <= 1e-10 or sigma <= 1e-10:
        return 1e-8
    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    v = S * math.exp(-q * tau) * _norm_pdf(d1) * sqrt_tau
    return v if v > 1e-8 else 1e-8


@njit(cache=True)
def bs_iv_scalar(target_price: float, S: float, K: float, tau: float, r: float, q: float, is_call: bool) -> float:
    """
    Safeguarded Newton-Raphson + bisection Black-Scholes IV solver.
    Returns np.nan if target_price is below intrinsic value or above upper bound.
    """
    if tau <= 1e-10 or target_price <= 0.0 or S <= 0.0 or K <= 0.0:
        return np.nan
    disc_S = S * math.exp(-q * tau)
    disc_K = K * math.exp(-r * tau)
    if is_call:
        intrinsic = max(disc_S - disc_K, 0.0)
        upper_b = disc_S
    else:
        intrinsic = max(disc_K - disc_S, 0.0)
        upper_b = disc_K

    if target_price <= intrinsic + 1e-10 or target_price >= upper_b - 1e-10:
        return np.nan

    lo = 1e-4
    hi = 5.0
    p_lo = bs_price_scalar(S, K, tau, r, q, lo, is_call)
    p_hi = bs_price_scalar(S, K, tau, r, q, hi, is_call)
    if target_price < p_lo:
        return np.nan
    if target_price > p_hi:
        hi = 10.0
        p_hi = bs_price_scalar(S, K, tau, r, q, hi, is_call)
        if target_price > p_hi:
            return np.nan

    # Brenner-Subrahmanyam style initial guess clamped inside [lo, hi]
    sigma = math.sqrt(2.0 * math.pi / tau) * (target_price / S)
    if sigma <= lo or sigma >= hi:
        sigma = 0.5 * (lo + hi)

    for _ in range(60):
        p = bs_price_scalar(S, K, tau, r, q, sigma, is_call)
        diff = p - target_price
        if abs(diff) < 1e-8:
            return sigma
        if diff < 0.0:
            lo = sigma
        else:
            hi = sigma
        if hi - lo < 1e-8:
            return 0.5 * (lo + hi)
        v = bs_vega_scalar(S, K, tau, r, q, sigma)
        if v > 1e-6:
            sigma_new = sigma - diff / v
            if lo < sigma_new < hi:
                sigma = sigma_new
            else:
                sigma = 0.5 * (lo + hi)
        else:
            sigma = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


@njit(cache=True)
def bs_iv_array(prices: np.ndarray, S0: float, strikes: np.ndarray, taus: np.ndarray,
                rates: np.ndarray, divs: np.ndarray, is_call: np.ndarray) -> np.ndarray:
    n = len(prices)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = bs_iv_scalar(prices[i], S0, strikes[i], taus[i], rates[i], divs[i], bool(is_call[i]))
    return out


@njit(cache=True)
def bs_vega_array(S0: float, strikes: np.ndarray, taus: np.ndarray,
                  rates: np.ndarray, divs: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    n = len(strikes)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = bs_vega_scalar(S0, strikes[i], taus[i], rates[i], divs[i], sigmas[i])
    return out


@njit(cache=True)
def _crr_american_numba(S: float, K: float, tau: float, r: float, q: float, sigma: float,
                        is_call: bool, n_steps: int) -> float:
    if tau <= 1e-10 or sigma <= 1e-10:
        if is_call:
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    dt = tau / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)

    if p <= 0.0 or p >= 1.0:
        return bs_price_scalar(S, K, tau, r, q, sigma, is_call)

    one_minus_p = 1.0 - p
    u2 = u * u

    V = np.empty(n_steps + 1, dtype=np.float64)
    # S_terminal[j] = S * u^(2j - n_steps)
    s_cur = S * (u ** (-n_steps))
    if is_call:
        for j in range(n_steps + 1):
            val = s_cur - K
            V[j] = val if val > 0.0 else 0.0
            s_cur *= u2
    else:
        for j in range(n_steps + 1):
            val = K - s_cur
            V[j] = val if val > 0.0 else 0.0
            s_cur *= u2

    for i in range(n_steps - 1, -1, -1):
        s_cur = S * (u ** (-i))
        if is_call:
            for j in range(i + 1):
                cont = disc * (p * V[j + 1] + one_minus_p * V[j])
                ex = s_cur - K
                V[j] = cont if cont > ex else ex
                s_cur *= u2
        else:
            for j in range(i + 1):
                cont = disc * (p * V[j + 1] + one_minus_p * V[j])
                ex = K - s_cur
                V[j] = cont if cont > ex else ex
                s_cur *= u2

    return V[0]


@njit(cache=True)
def compute_eep_array_numba(
    S_arr: np.ndarray, K_arr: np.ndarray, tau_arr: np.ndarray,
    r_arr: np.ndarray, q_arr: np.ndarray, sigma_arr: np.ndarray,
    is_call_arr: np.ndarray, n_steps: int = 200
) -> np.ndarray:
    """Compute exact CRR early exercise premium for EVERY contract (no skip heuristic)."""
    n = len(S_arr)
    eeps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        S = S_arr[i]
        K = K_arr[i]
        tau = tau_arr[i]
        r = r_arr[i]
        q = q_arr[i]
        sigma = sigma_arr[i]
        ic = bool(is_call_arr[i])
        if (math.isnan(S) or math.isnan(K) or math.isnan(tau) or
                math.isnan(r) or math.isnan(q) or math.isnan(sigma) or
                tau <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0):
            eeps[i] = 0.0
            continue
        p_eu = bs_price_scalar(S, K, tau, r, q, sigma, ic)
        p_am = _crr_american_numba(S, K, tau, r, q, sigma, ic, n_steps)
        diff = p_am - p_eu
        eeps[i] = diff if diff > 0.0 else 0.0
    return eeps


# ---------------------------------------------------------------------------
# 2. Numba-Compiled Heston CF + Cui et al. (2017) Analytical Jacobian
# ---------------------------------------------------------------------------

@njit(cache=True)
def _cf_and_grad_numba(
    u_arr: np.ndarray, S0: float, v0: float, T: float, r: float, q: float,
    kappa: float, theta: float, sigma_v: float, rho: float
):
    n = len(u_arr)
    phi = np.empty(n, dtype=np.complex128)
    grad_phi = np.empty((n, 5), dtype=np.complex128)

    lnS0 = math.log(S0)
    sigma_v_sq = sigma_v * sigma_v
    sigma_v_cu = sigma_v_sq * sigma_v
    rqT = (r - q) * T

    for k in range(n):
        u = u_arr[k]
        xi = kappa - 1j * rho * sigma_v * u
        u2_iu = u * u + 1j * u
        d2 = xi * xi + sigma_v_sq * u2_iu
        d = np.sqrt(d2)
        if d.real < 0.0:
            d = -d

        A1 = xi - d
        A2 = xi + d
        g = A1 / A2
        E = np.exp(-d * T)

        denom_gE = 1.0 - g * E
        denom_g = 1.0 - g
        term_log = np.log(denom_gE / denom_g)

        bracket = A1 * T - 2.0 * term_log
        C = rqT * 1j * u + (kappa * theta / sigma_v_sq) * bracket
        F = (1.0 - E) / denom_gE
        D = (A1 / sigma_v_sq) * F

        p = np.exp(1j * u * lnS0 + C + D * v0)
        phi[k] = p

        # Derivatives wrt kappa, theta, sigma_v, rho, v0
        # kappa
        dxi_k = 1.0 + 0.0j
        dd_k = xi / d
        dA1_k = dxi_k - dd_k
        dA2_k = dxi_k + dd_k
        A2_sq = A2 * A2
        dg_k = (dA1_k * A2 - A1 * dA2_k) / A2_sq
        dE_k = -T * dd_k * E
        dF_k = (-dE_k * denom_gE - (1.0 - E) * (-dg_k * E - g * dE_k)) / (denom_gE * denom_gE)
        dD_k = (dA1_k * F + A1 * dF_k) / sigma_v_sq
        dlog_k = (-dg_k * E - g * dE_k) / denom_gE + dg_k / denom_g
        dC_k = (theta / sigma_v_sq) * bracket + (kappa * theta / sigma_v_sq) * (dA1_k * T - 2.0 * dlog_k)
        grad_phi[k, 0] = p * (dC_k + dD_k * v0)

        # theta
        dC_t = (kappa / sigma_v_sq) * bracket
        grad_phi[k, 1] = p * dC_t

        # sigma_v
        dxi_s = -1j * rho * u
        dd_s = (xi * dxi_s + sigma_v * u2_iu) / d
        dA1_s = dxi_s - dd_s
        dA2_s = dxi_s + dd_s
        dg_s = (dA1_s * A2 - A1 * dA2_s) / A2_sq
        dE_s = -T * dd_s * E
        dF_s = (-dE_s * denom_gE - (1.0 - E) * (-dg_s * E - g * dE_s)) / (denom_gE * denom_gE)
        dD_s = (-2.0 / sigma_v_cu) * A1 * F + (dA1_s * F + A1 * dF_s) / sigma_v_sq
        dlog_s = (-dg_s * E - g * dE_s) / denom_gE + dg_s / denom_g
        dC_s = (-2.0 * kappa * theta / sigma_v_cu) * bracket + (kappa * theta / sigma_v_sq) * (dA1_s * T - 2.0 * dlog_s)
        grad_phi[k, 2] = p * (dC_s + dD_s * v0)

        # rho
        dxi_r = -1j * sigma_v * u
        dd_r = (xi * dxi_r) / d
        dA1_r = dxi_r - dd_r
        dA2_r = dxi_r + dd_r
        dg_r = (dA1_r * A2 - A1 * dA2_r) / A2_sq
        dE_r = -T * dd_r * E
        dF_r = (-dE_r * denom_gE - (1.0 - E) * (-dg_r * E - g * dE_r)) / (denom_gE * denom_gE)
        dD_r = (dA1_r * F + A1 * dF_r) / sigma_v_sq
        dlog_r = (-dg_r * E - g * dE_r) / denom_gE + dg_r / denom_g
        dC_r = (kappa * theta / sigma_v_sq) * (dA1_r * T - 2.0 * dlog_r)
        grad_phi[k, 3] = p * (dC_r + dD_r * v0)

        # v0
        grad_phi[k, 4] = p * D

    return phi, grad_phi


@njit(cache=True)
def _price_and_jac_slice_numba(
    S0: float, K_arr: np.ndarray, T: float, r: float, q: float,
    kappa: float, theta: float, sigma_v: float, rho: float, v0: float,
    u_nodes: np.ndarray, u_minus_i: np.ndarray, kernel_w_div_iu: np.ndarray
):
    """
    kernel_w_div_iu[m, n] = exp(-i * u[n] * ln(K[m])) * w[n] / (i * u[n])
    """
    M = len(K_arr)
    N = len(u_nodes)

    phi_u, grad_u = _cf_and_grad_numba(u_nodes, S0, v0, T, r, q, kappa, theta, sigma_v, rho)
    phi_ui, grad_ui = _cf_and_grad_numba(u_minus_i, S0, v0, T, r, q, kappa, theta, sigma_v, rho)

    disc_S = S0 * math.exp(-q * T)
    inv_denom1 = 1.0 / (S0 * math.exp((r - q) * T))
    inv_pi = 1.0 / math.pi

    prices = np.empty(M, dtype=np.float64)
    jac = np.empty((M, 5), dtype=np.float64)

    for m in range(M):
        sum_pi2 = 0.0
        sum_pi1 = 0.0
        j0_2 = 0.0; j1_2 = 0.0; j2_2 = 0.0; j3_2 = 0.0; j4_2 = 0.0
        j0_1 = 0.0; j1_1 = 0.0; j2_1 = 0.0; j3_1 = 0.0; j4_1 = 0.0

        for k in range(N):
            kw = kernel_w_div_iu[m, k]
            sum_pi2 += (kw * phi_u[k]).real
            sum_pi1 += (kw * phi_ui[k]).real

            j0_2 += (kw * grad_u[k, 0]).real
            j1_2 += (kw * grad_u[k, 1]).real
            j2_2 += (kw * grad_u[k, 2]).real
            j3_2 += (kw * grad_u[k, 3]).real
            j4_2 += (kw * grad_u[k, 4]).real

            j0_1 += (kw * grad_ui[k, 0]).real
            j1_1 += (kw * grad_ui[k, 1]).real
            j2_1 += (kw * grad_ui[k, 2]).real
            j3_1 += (kw * grad_ui[k, 3]).real
            j4_1 += (kw * grad_ui[k, 4]).real

        pi2 = 0.5 + inv_pi * sum_pi2
        pi1 = 0.5 + inv_pi * (sum_pi1 * inv_denom1)
        disc_K = K_arr[m] * math.exp(-r * T)
        prices[m] = disc_S * pi1 - disc_K * pi2

        s1 = disc_S * inv_pi * inv_denom1
        s2 = disc_K * inv_pi
        jac[m, 0] = s1 * j0_1 - s2 * j0_2
        jac[m, 1] = s1 * j1_1 - s2 * j1_2
        jac[m, 2] = s1 * j2_1 - s2 * j2_2
        jac[m, 3] = s1 * j3_1 - s2 * j3_2
        jac[m, 4] = s1 * j4_1 - s2 * j4_2

    return prices, jac


@njit(cache=True)
def _price_only_slice_numba(
    S0: float, K_arr: np.ndarray, T: float, r: float, q: float,
    kappa: float, theta: float, sigma_v: float, rho: float, v0: float,
    u_nodes: np.ndarray, u_minus_i: np.ndarray, kernel_w_div_iu: np.ndarray
) -> np.ndarray:
    """Fast call price evaluation without Jacobian (for OOS and diagnostics)."""
    M = len(K_arr)
    N = len(u_nodes)

    phi_u, _ = _cf_and_grad_numba(u_nodes, S0, v0, T, r, q, kappa, theta, sigma_v, rho)
    phi_ui, _ = _cf_and_grad_numba(u_minus_i, S0, v0, T, r, q, kappa, theta, sigma_v, rho)

    disc_S = S0 * math.exp(-q * T)
    inv_denom1 = 1.0 / (S0 * math.exp((r - q) * T))
    inv_pi = 1.0 / math.pi

    prices = np.empty(M, dtype=np.float64)
    for m in range(M):
        sum_pi2 = 0.0
        sum_pi1 = 0.0
        for k in range(N):
            kw = kernel_w_div_iu[m, k]
            sum_pi2 += (kw * phi_u[k]).real
            sum_pi1 += (kw * phi_ui[k]).real
        pi2 = 0.5 + inv_pi * sum_pi2
        pi1 = 0.5 + inv_pi * (sum_pi1 * inv_denom1)
        disc_K = K_arr[m] * math.exp(-r * T)
        prices[m] = disc_S * pi1 - disc_K * pi2
    return prices


# ---------------------------------------------------------------------------
# 3. Fast Multi-Objective Calibration Surface Wrapper (4 Objectives: L1,L2,L3,L5)
# ---------------------------------------------------------------------------

from src.utils.quadrature import get_gauss_legendre_nodes_weights

ACTIVE_OBJECTIVES = ("L1_dollar", "L2_relative", "L3_vega", "L5_spread")


class FastSurfaceEvaluator:
    """
    Precomputes quadrature kernels, market European IVs, market Vegas, and
    residual weights once per daily surface, supporting ultra-fast evaluation
    across L1, L2, L3, and L5, plus common pricing metrics.
    """

    def __init__(
        self,
        S0: float,
        strikes: np.ndarray,
        maturities: np.ndarray,
        market_prices_eu: np.ndarray,
        rates: np.ndarray,
        dividends: np.ndarray,
        is_call: np.ndarray,
        bid_ask_spreads: np.ndarray,
        market_ivs_eu: np.ndarray = None,
        provider_ivs: np.ndarray = None,
        n_quad: int = 64,
    ):
        self.S0 = float(S0)
        self.strikes = np.asarray(strikes, dtype=np.float64)
        self.maturities = np.asarray(maturities, dtype=np.float64)
        self.market_prices = np.asarray(market_prices_eu, dtype=np.float64)
        self.rates = np.asarray(rates, dtype=np.float64)
        self.dividends = np.asarray(dividends, dtype=np.float64)
        self.is_call = np.asarray(is_call, dtype=bool)
        self.bid_ask_spreads = np.maximum(np.asarray(bid_ask_spreads, dtype=np.float64), 0.01)
        self.N = len(self.strikes)

        # Invert consistent European BS IVs from market_prices_eu if not precomputed
        if market_ivs_eu is not None:
            self.market_ivs_eu = np.asarray(market_ivs_eu, dtype=np.float64)
        else:
            self.market_ivs_eu = bs_iv_array(
                self.market_prices, self.S0, self.strikes, self.maturities,
                self.rates, self.dividends, self.is_call
            )

        # For Vega weights in L3: prefer consistent European BS IV, fallback to provider IV
        iv_for_vega = self.market_ivs_eu.copy()
        invalid_iv = ~np.isfinite(iv_for_vega) | (iv_for_vega <= 0.0)
        if np.any(invalid_iv) and provider_ivs is not None:
            p_ivs = np.asarray(provider_ivs, dtype=np.float64)
            use_prov = invalid_iv & np.isfinite(p_ivs) & (p_ivs > 0.0)
            iv_for_vega[use_prov] = p_ivs[use_prov]
            invalid_iv = ~np.isfinite(iv_for_vega) | (iv_for_vega <= 0.0)
        if np.any(invalid_iv):
            iv_for_vega[invalid_iv] = 0.20

        self.market_vegas = np.maximum(
            bs_vega_array(self.S0, self.strikes, self.maturities, self.rates, self.dividends, iv_for_vega),
            1e-6,
        )

        # Precompute weight vectors for all 4 objectives
        self.weights_map = {
            "L1_dollar": np.ones(self.N, dtype=np.float64),
            "L2_relative": 1.0 / np.maximum(np.abs(self.market_prices), 0.01),
            "L3_vega": 1.0 / self.market_vegas,
            "L5_spread": 1.0 / self.bid_ask_spreads,
        }

        # Precompute quadrature nodes and complex kernels per unique maturity
        nodes, quad_w = get_gauss_legendre_nodes_weights(n_quad, a=1e-4, b=150.0)
        self.u_nodes = np.ascontiguousarray(nodes, dtype=np.complex128)
        self.u_minus_i = np.ascontiguousarray(nodes - 1j, dtype=np.complex128)

        w_div_iu = quad_w / (1j * nodes)  # shape (Q,)
        unique_T = np.unique(self.maturities)
        self.slices = []
        for T in unique_T:
            idx = np.where(self.maturities == T)[0]
            K_sub = np.ascontiguousarray(self.strikes[idx], dtype=np.float64)
            lnK = np.log(K_sub)
            kernel = np.exp(-1j * np.outer(lnK, nodes)) * w_div_iu[None, :]
            kernel = np.ascontiguousarray(kernel, dtype=np.complex128)
            r_val = float(self.rates[idx[0]])
            q_val = float(self.dividends[idx[0]])
            put_mask = ~self.is_call[idx]
            disc_S = self.S0 * math.exp(-q_val * float(T))
            disc_K_puts = K_sub[put_mask] * math.exp(-r_val * float(T))
            self.slices.append((idx, K_sub, float(T), r_val, q_val, kernel, put_mask, disc_S, disc_K_puts))

    def compute_model_prices_and_jacobian(self, theta: np.ndarray):
        kappa, theta_val, sigma_v, rho, v0 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
        model_prices = np.empty(self.N, dtype=np.float64)
        jacobian = np.empty((self.N, 5), dtype=np.float64)

        for idx, K_sub, T, r_val, q_val, kernel, put_mask, disc_S, disc_K_puts in self.slices:
            call_p, jac_sub = _price_and_jac_slice_numba(
                self.S0, K_sub, T, r_val, q_val,
                kappa, theta_val, sigma_v, rho, v0,
                self.u_nodes, self.u_minus_i, kernel
            )
            if np.any(put_mask):
                call_p[put_mask] = call_p[put_mask] - disc_S + disc_K_puts
            model_prices[idx] = call_p
            jacobian[idx, :] = jac_sub

        return model_prices, jacobian

    def compute_model_prices(self, theta: np.ndarray) -> np.ndarray:
        kappa, theta_val, sigma_v, rho, v0 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
        model_prices = np.empty(self.N, dtype=np.float64)
        for idx, K_sub, T, r_val, q_val, kernel, put_mask, disc_S, disc_K_puts in self.slices:
            call_p = _price_only_slice_numba(
                self.S0, K_sub, T, r_val, q_val,
                kappa, theta_val, sigma_v, rho, v0,
                self.u_nodes, self.u_minus_i, kernel
            )
            if np.any(put_mask):
                call_p[put_mask] = call_p[put_mask] - disc_S + disc_K_puts
            model_prices[idx] = call_p
        return model_prices

    def evaluate_objective(self, theta: np.ndarray, obj_name: str):
        model_prices, raw_jac = self.compute_model_prices_and_jacobian(theta)
        w = self.weights_map[obj_name]
        residuals = w * (model_prices - self.market_prices)
        jacobian = w[:, None] * raw_jac
        loss = 0.5 * float(np.sum(residuals * residuals))
        return residuals, jacobian, loss

    def evaluate_common_metrics(self, theta: np.ndarray, bid_eu: np.ndarray = None, ask_eu: np.ndarray = None) -> dict:
        """
        Compute unified pricing evaluation metrics on identical European option observations.
        Returns dict with separate valid sample counts for price-based and IV-based metrics.
        """
        model_prices = self.compute_model_prices(theta)
        model_prices_clipped = np.maximum(model_prices, 0.0)
        err = model_prices_clipped - self.market_prices

        dollar_rmse = float(np.sqrt(np.mean(err ** 2)))
        dollar_mae = float(np.mean(np.abs(err)))

        rel_err = err / np.maximum(np.abs(self.market_prices), 0.01)
        rel_rmse = float(np.sqrt(np.mean(rel_err ** 2)))

        spread_err = err / self.bid_ask_spreads
        spread_norm_rmse = float(np.sqrt(np.mean(spread_err ** 2)))
        spread_norm_mae = float(np.mean(np.abs(spread_err)))

        if bid_eu is not None and ask_eu is not None:
            within_spread = (model_prices_clipped >= bid_eu) & (model_prices_clipped <= ask_eu)
        else:
            within_spread = np.abs(err) <= 0.5 * self.bid_ask_spreads
        bid_ask_coverage = float(np.mean(within_spread)) * 100.0

        # IV metrics (evaluation metric only!)
        model_ivs = bs_iv_array(
            model_prices_clipped, self.S0, self.strikes, self.maturities,
            self.rates, self.dividends, self.is_call
        )
        valid_iv = np.isfinite(model_ivs) & np.isfinite(self.market_ivs_eu)
        n_valid_iv = int(np.sum(valid_iv))
        if n_valid_iv > 0:
            iv_diff = model_ivs[valid_iv] - self.market_ivs_eu[valid_iv]
            iv_rmse = float(np.sqrt(np.mean(iv_diff ** 2)))
            iv_mae = float(np.mean(np.abs(iv_diff)))
        else:
            iv_rmse = float("nan")
            iv_mae = float("nan")

        return {
            "n_eval_price": self.N,
            "n_eval_iv": n_valid_iv,
            "dollar_rmse": dollar_rmse,
            "dollar_mae": dollar_mae,
            "rel_rmse": rel_rmse,
            "iv_rmse": iv_rmse,
            "iv_mae": iv_mae,
            "spread_norm_rmse": spread_norm_rmse,
            "spread_norm_mae": spread_norm_mae,
            "bid_ask_coverage_pct": bid_ask_coverage,
        }
