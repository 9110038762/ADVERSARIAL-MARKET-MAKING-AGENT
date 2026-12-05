"""Market-making strategy orchestrator supporting baseline, adaptive, and adversarial modes."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Optional

from src.market.market_analyzer import MarketFeatures, MarketRegime
from src.market.market_data import Side
from src.risk.inventory import InventoryManager
from src.risk.risk_manager import OrderIntent
from src.risk.toxicity import ToxicityAssessment, ToxicityDetector, ToxicityLevel
from src.strategy.fair_value import FairValueEngine, FairValueEstimate
from src.strategy.pricing import AvellanedaStoikovPricer, QuoteCandidate
from src.strategy.spread_optimizer import SpreadBreakdown
from src.utils.validation import round_to_lot, round_to_tick, to_decimal


class StrategyMode(str, Enum):
    """Three benchmarkable market-making strategies."""

    FIXED_SPREAD = "FIXED_SPREAD"                  # Strategy A: Fixed-spread baseline
    ADAPTIVE_NO_TOXICITY = "ADAPTIVE_NO_TOXICITY"  # Strategy B: Avellaneda-Stoikov without toxicity guard
    ADVERSARIAL_AGENT = "ADVERSARIAL_AGENT"        # Strategy C: Full toxicity-aware adaptive agent


@dataclass(frozen=True, slots=True)
class StrategyDecision:
    """Complete strategy decision artifact for execution, analytics, and dashboarding."""

    mode: StrategyMode
    fair_value: FairValueEstimate
    quote: QuoteCandidate
    toxicity: Optional[ToxicityAssessment]
    order_intents: tuple[OrderIntent, ...]
    cancel_existing: bool
    explanation: str


@dataclass(slots=True)
class MarketMakerStrategy:
    """Generates inventory-aware, toxicity-resilient two-sided or protective quotes."""

    mode: StrategyMode = StrategyMode.ADVERSARIAL_AGENT
    base_quote_size: Decimal = Decimal("10")
    lot_size: Decimal = Decimal("1")
    tick_size: Decimal = Decimal("0.01")
    fixed_spread_ticks: int = 8
    fair_value_engine: FairValueEngine = None  # type: ignore[assignment]
    pricer: AvellanedaStoikovPricer = None  # type: ignore[assignment]
    toxicity_detector: ToxicityDetector = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.base_quote_size = to_decimal(self.base_quote_size, "base_quote_size")
        self.lot_size = to_decimal(self.lot_size, "lot_size")
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        if self.fair_value_engine is None:
            self.fair_value_engine = FairValueEngine(tick_size=self.tick_size)
        if self.pricer is None:
            self.pricer = AvellanedaStoikovPricer(tick_size=self.tick_size)
        if self.toxicity_detector is None:
            self.toxicity_detector = ToxicityDetector()

    def generate_quotes(
        self,
        features: MarketFeatures,
        inventory: InventoryManager,
    ) -> StrategyDecision:
        """Compute fair value, toxicity posture, reservation price, and order intents."""
        if features.regime == MarketRegime.HALTED or features.mid_price <= Decimal("0"):
            zero_spread = SpreadBreakdown(0.0, 0.0, 0.0, 0.0, 1.0, Decimal("0"))
            empty_fv = FairValueEstimate(
                fair_value=Decimal("0"),
                baseline_mid_imbalance=Decimal("0"),
                weighted_mid_anchor=0.0,
                imbalance_adjustment=0.0,
                flow_adjustment=0.0,
                momentum_adjustment=0.0,
                damping_factor=0.0,
            )
            empty_q = QuoteCandidate(
                bid_price=None,
                ask_price=None,
                bid_qty=Decimal("0"),
                ask_qty=Decimal("0"),
                fair_value=Decimal("0"),
                reservation_price=Decimal("0"),
                dynamic_spread=Decimal("0"),
                spread_breakdown=zero_spread,
                rationale="Market halted; cancelling quotes",
            )
            return StrategyDecision(
                mode=self.mode,
                fair_value=empty_fv,
                quote=empty_q,
                toxicity=None,
                order_intents=(),
                cancel_existing=True,
                explanation="Market halted; all quotes withdrawn.",
            )

        if self.mode == StrategyMode.FIXED_SPREAD:
            return self._fixed_spread_quotes(features, inventory)

        fv_est = self.fair_value_engine.estimate(features)
        tox: Optional[ToxicityAssessment] = None
        spread_mult = 1.0
        size_mult = 1.0
        cancel_existing = True  # Refresh quotes each tick

        if self.mode == StrategyMode.ADVERSARIAL_AGENT:
            tox = self.toxicity_detector.assess(features)
            spread_mult = tox.spread_multiplier
            size_mult = tox.size_multiplier

        bid_qty, ask_qty, quote_bid, quote_ask, mode_note = self._compute_sizes_and_sides(
            inventory=inventory,
            toxicity=tox,
            size_mult=size_mult,
        )

        quote = self.pricer.compute_quotes(
            fair_price=fv_est.fair_value,
            inventory=inventory.position,
            features=features,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            toxicity_spread_multiplier=spread_mult,
            quote_bid=quote_bid,
            quote_ask=quote_ask,
            rationale=mode_note,
        )

        intents: list[OrderIntent] = []
        if quote.bid_price is not None and quote.bid_qty > Decimal("0"):
            intents.append(
                OrderIntent(
                    side=Side.BUY,
                    price=quote.bid_price,
                    quantity=quote.bid_qty,
                    rationale=mode_note,
                )
            )
        if quote.ask_price is not None and quote.ask_qty > Decimal("0"):
            intents.append(
                OrderIntent(
                    side=Side.SELL,
                    price=quote.ask_price,
                    quantity=quote.ask_qty,
                    rationale=mode_note,
                )
            )

        return StrategyDecision(
            mode=self.mode,
            fair_value=fv_est,
            quote=quote,
            toxicity=tox,
            order_intents=tuple(intents),
            cancel_existing=cancel_existing,
            explanation=mode_note,
        )

    def _fixed_spread_quotes(
        self,
        features: MarketFeatures,
        inventory: InventoryManager,
    ) -> StrategyDecision:
        """Strategy A: Symmetric fixed-spread baseline around mid-price."""
        mid = features.mid_price
        half = (Decimal(self.fixed_spread_ticks) * self.tick_size) / Decimal("2")
        bid_px = max(self.tick_size, round_to_tick(mid - half, self.tick_size, mode="down"))
        ask_px = round_to_tick(mid + half, self.tick_size, mode="up")
        if bid_px >= ask_px:
            ask_px = bid_px + self.tick_size

        bid_qty = min(self.base_quote_size, inventory.remaining_buy_capacity())
        ask_qty = min(self.base_quote_size, inventory.remaining_sell_capacity())
        bid_qty = round_to_lot(bid_qty, self.lot_size)
        ask_qty = round_to_lot(ask_qty, self.lot_size)

        breakdown = SpreadBreakdown(
            as_optimal_spread=float(ask_px - bid_px),
            transaction_cost_buffer=0.0,
            volatility_buffer=0.0,
            liquidity_buffer=0.0,
            toxicity_multiplier=1.0,
            final_spread=ask_px - bid_px,
        )
        fv = FairValueEstimate(
            fair_value=mid,
            baseline_mid_imbalance=mid,
            weighted_mid_anchor=float(mid),
            imbalance_adjustment=0.0,
            flow_adjustment=0.0,
            momentum_adjustment=0.0,
            damping_factor=1.0,
        )
        quote = QuoteCandidate(
            bid_price=bid_px if bid_qty > Decimal("0") else None,
            ask_price=ask_px if ask_qty > Decimal("0") else None,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            fair_value=mid,
            reservation_price=mid,
            dynamic_spread=ask_px - bid_px,
            spread_breakdown=breakdown,
            rationale="Fixed-spread baseline around mid-price",
        )
        intents: list[OrderIntent] = []
        if quote.bid_price is not None and quote.bid_qty > Decimal("0"):
            intents.append(OrderIntent(Side.BUY, quote.bid_price, quote.bid_qty, "Fixed baseline bid"))
        if quote.ask_price is not None and quote.ask_qty > Decimal("0"):
            intents.append(OrderIntent(Side.SELL, quote.ask_price, quote.ask_qty, "Fixed baseline ask"))
        return StrategyDecision(
            mode=self.mode,
            fair_value=fv,
            quote=quote,
            toxicity=None,
            order_intents=tuple(intents),
            cancel_existing=True,
            explanation="Fixed-spread symmetric baseline",
        )

    def _compute_sizes_and_sides(
        self,
        inventory: InventoryManager,
        toxicity: Optional[ToxicityAssessment],
        size_mult: float,
    ) -> tuple[Decimal, Decimal, bool, bool, str]:
        util = inventory.position_utilization()
        pos = inventory.position

        # Inventory-aware size tapering: aggressively curb inventory-increasing side
        if pos > Decimal("0"):
            buy_scale = max(0.0, 1.0 - util)
            sell_scale = min(1.3, 1.0 + 0.3 * util)
        elif pos < Decimal("0"):
            buy_scale = min(1.3, 1.0 + 0.3 * util)
            sell_scale = max(0.0, 1.0 - util)
        else:
            buy_scale = 1.0
            sell_scale = 1.0

        quote_bid = True
        quote_ask = True
        note = "Adaptive Avellaneda-Stoikov quoting"

        if toxicity is not None:
            if toxicity.level == ToxicityLevel.CRITICAL:
                # Protective quoting mode: cancel risky side / unwind-only if exposed
                if pos > Decimal("0"):
                    quote_bid = False
                    quote_ask = True
                    note = "CRITICAL toxicity: protective long-unwind ask only"
                elif pos < Decimal("0"):
                    quote_bid = True
                    quote_ask = False
                    note = "CRITICAL toxicity: protective short-unwind bid only"
                else:
                    quote_bid = False
                    quote_ask = False
                    note = "CRITICAL toxicity: flat inventory, quoting paused"
            elif toxicity.level == ToxicityLevel.HIGH:
                if toxicity.toxic_direction == Side.BUY:
                    # Informed buyers sweeping asks -> trim/pull ask exposure or raise spread
                    sell_scale *= 0.5
                    note = f"HIGH toxicity (informed BUY flow, score={toxicity.score:.1f}): widened & trimmed ask"
                elif toxicity.toxic_direction == Side.SELL:
                    buy_scale *= 0.5
                    note = f"HIGH toxicity (informed SELL flow, score={toxicity.score:.1f}): widened & trimmed bid"
                else:
                    note = f"HIGH toxicity (score={toxicity.score:.1f}): widened spread & reduced size"
            elif toxicity.level == ToxicityLevel.MODERATE:
                note = f"MODERATE toxicity (score={toxicity.score:.1f}): spread widened"

        raw_bid_qty = self.base_quote_size * Decimal(f"{buy_scale * size_mult:.4f}")
        raw_ask_qty = self.base_quote_size * Decimal(f"{sell_scale * size_mult:.4f}")

        bid_qty = round_to_lot(min(raw_bid_qty, inventory.remaining_buy_capacity()), self.lot_size)
        ask_qty = round_to_lot(min(raw_ask_qty, inventory.remaining_sell_capacity()), self.lot_size)

        if bid_qty <= Decimal("0"):
            quote_bid = False
        if ask_qty <= Decimal("0"):
            quote_ask = False

        return bid_qty, ask_qty, quote_bid, quote_ask, note
