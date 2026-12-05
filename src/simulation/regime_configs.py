"""
Configuration for 10 Synthetic Simulation Regimes.

Defines the mathematical parameters, noise models, and economic rationale
for 10 distinct market regimes to test objective function parameter recovery:
  - L1 (Dollar SSE)
  - L2 (Relative SSE)
  - L3 (Vega-weighted SSE)
  - L5 (Bid-Ask Spread-Weighted SSE)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass(frozen=True)
class SyntheticRegime:
    regime_id: str
    name: str
    description: str
    true_params: np.ndarray  # [kappa, theta, sigma_v, rho, v0]
    sigma_noise: float       # Additive Gaussian price noise std dev
    spread_fraction: float   # Relative bid-ask spread fraction (spread / mid)
    
    @property
    def feller_condition_holds(self) -> bool:
        kappa, theta, sigma_v = self.true_params[0], self.true_params[1], self.true_params[2]
        return (2.0 * kappa * theta) > (sigma_v ** 2)

    @property
    def feller_ratio(self) -> float:
        kappa, theta, sigma_v = self.true_params[0], self.true_params[1], self.true_params[2]
        return float((2.0 * kappa * theta) / (sigma_v ** 2))


# Define the 10 representative regimes
SYNTHETIC_REGIMES: Dict[str, SyntheticRegime] = {
    "R01_LowVol": SyntheticRegime(
        regime_id="R01_LowVol",
        name="Low Volatility Complacency",
        description="Compressed volatility, calm bull market, low pricing noise",
        true_params=np.array([2.00, 0.020, 0.30, -0.50, 0.015]),
        sigma_noise=0.005,
        spread_fraction=0.010,
    ),
    "R02_NormalSteady": SyntheticRegime(
        regime_id="R02_NormalSteady",
        name="Normal Steady Market",
        description="Standard equilibrium market condition with moderate vol and skew",
        true_params=np.array([2.50, 0.040, 0.40, -0.65, 0.035]),
        sigma_noise=0.010,
        spread_fraction=0.015,
    ),
    "R03_ElevatedVol": SyntheticRegime(
        regime_id="R03_ElevatedVol",
        name="Elevated Uncertainty",
        description="Impending macro risk, higher variance level, moderate spread widening",
        true_params=np.array([2.50, 0.060, 0.45, -0.70, 0.080]),
        sigma_noise=0.015,
        spread_fraction=0.025,
    ),
    "R04_CrisisCrash": SyntheticRegime(
        regime_id="R04_CrisisCrash",
        name="Acute Crisis Crash",
        description="Market panic, sharp volatility spike, high noise and wide spreads",
        true_params=np.array([3.50, 0.100, 0.55, -0.80, 0.180]),
        sigma_noise=0.030,
        spread_fraction=0.040,
    ),
    "R05_FastMeanReversion": SyntheticRegime(
        regime_id="R05_FastMeanReversion",
        name="Fast Mean-Reversion",
        description="Rapid return to long-run variance level following temporary shock",
        true_params=np.array([6.00, 0.040, 0.40, -0.60, 0.060]),
        sigma_noise=0.010,
        spread_fraction=0.015,
    ),
    "R06_SlowMeanReversion": SyntheticRegime(
        regime_id="R06_SlowMeanReversion",
        name="Slow Mean-Reversion",
        description="Persistent volatility clustering, memory in volatility trajectory",
        true_params=np.array([0.80, 0.040, 0.35, -0.60, 0.035]),
        sigma_noise=0.010,
        spread_fraction=0.015,
    ),
    "R07_FellerViolation": SyntheticRegime(
        regime_id="R07_FellerViolation",
        name="Feller Condition Violation",
        description="High vol-of-vol where 2*kappa*theta < sigma_v^2 (variance hits zero boundary)",
        true_params=np.array([1.00, 0.030, 0.60, -0.65, 0.030]),  # 2*1*0.03 = 0.06 < 0.36
        sigma_noise=0.015,
        spread_fraction=0.020,
    ),
    "R08_ExtremeLeverage": SyntheticRegime(
        regime_id="R08_ExtremeLeverage",
        name="Extreme Downside Skew / Leverage",
        description="Deep negative correlation between returns and volatility",
        true_params=np.array([2.50, 0.040, 0.50, -0.88, 0.040]),
        sigma_noise=0.010,
        spread_fraction=0.015,
    ),
    "R09_NearSymmetricSkew": SyntheticRegime(
        regime_id="R09_NearSymmetricSkew",
        name="Mild Leverage / Near Symmetric",
        description="Low return-volatility correlation, flatter implied volatility skew",
        true_params=np.array([2.50, 0.040, 0.25, -0.15, 0.035]),
        sigma_noise=0.010,
        spread_fraction=0.015,
    ),
    "R10_WideSpreadIlliquid": SyntheticRegime(
        regime_id="R10_WideSpreadIlliquid",
        name="Illiquid / Microstructure Friction",
        description="Substantial bid-ask spread and observation noise, penalizes unweighted losses",
        true_params=np.array([2.50, 0.040, 0.45, -0.65, 0.040]),
        sigma_noise=0.025,
        spread_fraction=0.050,
    ),
}


def get_all_regimes() -> List[SyntheticRegime]:
    """Return all 10 synthetic regimes."""
    return list(SYNTHETIC_REGIMES.values())


def get_regime(regime_id: str) -> SyntheticRegime:
    """Retrieve a synthetic regime by ID."""
    if regime_id not in SYNTHETIC_REGIMES:
        raise KeyError(f"Unknown synthetic regime: {regime_id}. Available: {list(SYNTHETIC_REGIMES.keys())}")
    return SYNTHETIC_REGIMES[regime_id]
