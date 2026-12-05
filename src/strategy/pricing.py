"""Avellaneda-Stoikov reservation pricing and tick-aligned quote generation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from src.market.market_analyzer import MarketFeatures
from src.strategy.spread_optimizer import SpreadBreakdown, SpreadOptimizer
from src.utils.validation import round_to_tick, to_decimal


@dataclass(frozen=True, slots=True)
class QuoteCandidate:
    """Two-sided quote proposal prior to independent risk validation."""

    bid_price: Optional[Decimal]
    ask_price: Optional[Decimal]
    bid_qty: Decimal
    ask_qty: Decimal
    fair_value: Decimal
    reservation_price: Decimal
    dynamic_spread: Decimal
    spread_breakdown: SpreadBreakdown
    rationale: str


@dataclass(slots=True)
class AvellanedaStoikovPricer:
    """
    Computes reservation price and tick-valid bid/ask quotes.

    Avellaneda-Stoikov (2008) Reservation Price:
        r = S - q * gamma * sigma_price^2 * tau

    Assumptions & Scope:
        - Assumes mid-price follows arithmetic Brownian motion with instantaneous
          price-unit variance sigma_price^2 = (S * sigma_log_return)^2 over horizon tau.
        - Assumes CARA utility with risk aversion gamma and exponential fill arrival intensity.
        - Outside stationary Poisson flow (e.g. jump regimes, toxic informed sweeps),
          optimality does not hold; toxicity multipliers and independent risk limits guard quotes.
    """

    gamma: float = 0.15
    horizon_tau: float = 1.0
    tick_size: Decimal = Decimal("0.01")
    min_price: Decimal = Decimal("0.01")
    spread_optimizer: Optional[SpreadOptimizer] = None

    def __post_init__(self) -> None:
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        self.min_price = to_decimal(self.min_price, "min_price")
        if self.spread_optimizer is None:
            self.spread_optimizer = SpreadOptimizer(
                gamma=self.gamma,
                horizon_tau=self.horizon_tau,
                tick_size=self.tick_size,
            )

    def reservation_price(
        self,
        fair_price: Decimal,
        inventory: Decimal,
        volatility_log_return: float,
    ) -> Decimal:
        """Compute r = S - q * gamma * (S * sigma_ret)^2 * tau."""
        s_float = float(fair_price)
        q_float = float(inventory)
        sigma_price = s_float * max(0.0, volatility_log_return)
        r_float = s_float - (q_float * self.gamma * (sigma_price ** 2) * self.horizon_tau)
        r_clamped = max(float(self.min_price), r_float)
        precision = self.tick_size * Decimal("0.01")
        return Decimal(f"{r_clamped:.8f}").quantize(precision)

    def compute_quotes(
        self,
        fair_price: Decimal,
        inventory: Decimal,
        features: MarketFeatures,
        bid_qty: Decimal,
        ask_qty: Decimal,
        toxicity_spread_multiplier: float = 1.0,
        quote_bid: bool = True,
        quote_ask: bool = True,
        rationale: str = "Avellaneda-Stoikov adaptive quote",
    ) -> QuoteCandidate:
        """Compute tick-aligned bid and ask quotes guaranteeing bid < ask."""
        assert self.spread_optimizer is not None
        sigma_eff = max(features.rolling_volatility, features.short_term_volatility)
        res_px = self.reservation_price(fair_price, inventory, sigma_eff)
        breakdown = self.spread_optimizer.compute_spread(
            fair_price=fair_price,
            features=features,
            toxicity_spread_multiplier=toxicity_spread_multiplier,
        )

        half_spread = breakdown.final_spread / Decimal("2")
        raw_bid = max(self.min_price, res_px - half_spread)
        raw_ask = max(self.min_price + self.tick_size, res_px + half_spread)

        bid_tick = round_to_tick(raw_bid, self.tick_size, mode="down")
        ask_tick = round_to_tick(raw_ask, self.tick_size, mode="up")

        bid_tick = max(self.min_price, bid_tick)
        if bid_tick >= ask_tick:
            ask_tick = bid_tick + self.tick_size

        final_bid = bid_tick if (quote_bid and bid_qty > Decimal("0")) else None
        final_ask = ask_tick if (quote_ask and ask_qty > Decimal("0")) else None

        if final_bid is not None and final_ask is not None and final_bid >= final_ask:
            final_ask = final_bid + self.tick_size

        return QuoteCandidate(
            bid_price=final_bid,
            ask_price=final_ask,
            bid_qty=bid_qty if final_bid is not None else Decimal("0"),
            ask_qty=ask_qty if final_ask is not None else Decimal("0"),
            fair_value=fair_price,
            reservation_price=res_px,
            dynamic_spread=ask_tick - bid_tick,
            spread_breakdown=breakdown,
            rationale=rationale,
        )
