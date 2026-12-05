"""Dynamic spread optimization incorporating Avellaneda-Stoikov, costs, and toxicity."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math

from src.market.market_analyzer import MarketFeatures
from src.utils.validation import to_decimal


@dataclass(frozen=True, slots=True)
class SpreadBreakdown:
    """Decomposed dynamic spread components in price units."""

    as_optimal_spread: float
    transaction_cost_buffer: float
    volatility_buffer: float
    liquidity_buffer: float
    toxicity_multiplier: float
    final_spread: Decimal


@dataclass(slots=True)
class SpreadOptimizer:
    """Computes bounded, cost-aware, toxicity-adjusted bid-ask spreads."""

    gamma: float = 0.15
    kappa: float = 20.0
    horizon_tau: float = 1.0
    min_spread_ticks: int = 2
    max_spread_ticks: int = 100
    transaction_cost_bps: float = 1.0
    volatility_spread_mult: float = 1.5
    liquidity_spread_mult: float = 0.5
    tick_size: Decimal = Decimal("0.01")

    def __post_init__(self) -> None:
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        if self.gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {self.gamma}")
        if self.kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {self.kappa}")
        if self.horizon_tau <= 0.0:
            raise ValueError(f"horizon_tau must be positive, got {self.horizon_tau}")
        if self.min_spread_ticks < 1:
            raise ValueError("min_spread_ticks must be >= 1")
        if self.max_spread_ticks < self.min_spread_ticks:
            raise ValueError("max_spread_ticks must be >= min_spread_ticks")

    def compute_spread(
        self,
        fair_price: Decimal,
        features: MarketFeatures,
        toxicity_spread_multiplier: float = 1.0,
    ) -> SpreadBreakdown:
        """
        Compute dynamic bid-ask spread around reservation price.

        Avellaneda-Stoikov optimal spread approximation:
            delta = gamma * sigma_price^2 * tau + (2 / gamma) * ln(1 + gamma / k)
        where sigma_price = fair_price * sigma_log_return converts dimensionless return
        volatility into price-level volatility per unit horizon.
        """
        s_float = float(fair_price)
        if s_float <= 0.0:
            raise ValueError(f"fair_price must be positive, got {fair_price}")

        sigma_ret = max(features.rolling_volatility, features.short_term_volatility)
        sigma_price = s_float * sigma_ret

        as_spread = (
            self.gamma * (sigma_price ** 2) * self.horizon_tau
            + (2.0 / self.gamma) * math.log(1.0 + (self.gamma / self.kappa))
        )

        tx_buffer = 2.0 * s_float * (self.transaction_cost_bps / 10000.0)
        vol_buffer = self.volatility_spread_mult * sigma_price
        liq_deficit = max(0.0, 1.0 - features.liquidity_score)
        liq_buffer = self.liquidity_spread_mult * liq_deficit * s_float * 0.002

        raw_spread = (as_spread + tx_buffer + vol_buffer + liq_buffer) * max(
            1.0, toxicity_spread_multiplier
        )

        min_spread = float(self.tick_size) * self.min_spread_ticks
        max_spread = float(self.tick_size) * self.max_spread_ticks
        bounded = max(min_spread, min(max_spread, raw_spread))

        spread_dec = Decimal(f"{bounded:.8f}").quantize(self.tick_size * Decimal("0.01"))
        return SpreadBreakdown(
            as_optimal_spread=as_spread,
            transaction_cost_buffer=tx_buffer,
            volatility_buffer=vol_buffer,
            liquidity_buffer=liq_buffer,
            toxicity_multiplier=max(1.0, toxicity_spread_multiplier),
            final_spread=spread_dec,
        )
