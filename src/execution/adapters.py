"""Venue execution adapters isolating local simulation from future official Yubi APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
import random
from typing import Optional

from src.execution.fill_processor import FillEvent
from src.execution.order_manager import Order
from src.market.market_data import MarketSnapshot, Side
from src.utils.validation import round_to_lot, to_decimal


class ExchangeAdapter(ABC):
    """Abstract interface separating strategy/execution core from venue connectivity."""

    @abstractmethod
    def submit_order(self, order: Order) -> tuple[bool, str]:
        """Submit an order to the venue; returns (accepted, message)."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order on the venue."""

    @abstractmethod
    def match_step(self, snapshot: MarketSnapshot) -> list[FillEvent]:
        """Advance venue matching for the current causal market snapshot."""


@dataclass(slots=True)
class LocalSimulatorAdapter(ExchangeAdapter):
    """
    Deterministic local execution venue adapter.

    Evaluates fills strictly using the current `MarketSnapshot` (no look-ahead),
    modeling passive touch/cross execution, probabilistic partial fills, slippage,
    maker fees, and optional execution latency in ticks.
    """

    random_seed: int = 42
    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal("1")
    maker_fee_bps: float = 1.0
    slippage_bps: float = 0.5
    base_fill_probability: float = 0.55
    partial_fill_probability: float = 0.30
    execution_delay_ticks: int = 0
    _rng: random.Random = field(init=False)
    _resting_orders: dict[str, Order] = field(default_factory=dict, init=False)
    _exec_counter: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        self.lot_size = to_decimal(self.lot_size, "lot_size")
        self._rng = random.Random(self.random_seed)

    def submit_order(self, order: Order) -> tuple[bool, str]:
        self._resting_orders[order.order_id] = order
        return True, "Accepted by LocalSimulatorAdapter"

    def cancel_order(self, order_id: str) -> bool:
        return self._resting_orders.pop(order_id, None) is not None

    def match_step(self, snapshot: MarketSnapshot) -> list[FillEvent]:
        """Determine deterministic passive/aggressive fills against current snapshot only."""
        if snapshot.is_halted or not snapshot.bids or not snapshot.asks:
            return []

        best_bid = snapshot.bids[0].price
        best_ask = snapshot.asks[0].price
        last_trade = snapshot.last_trade
        fills: list[FillEvent] = []

        # Deterministic iteration order by order_id
        for order_id in sorted(list(self._resting_orders.keys())):
            order = self._resting_orders.get(order_id)
            if order is None or not order.is_active or order.remaining_qty <= Decimal("0"):
                self._resting_orders.pop(order_id, None)
                continue

            if (snapshot.sequence_id - order.created_seq) < self.execution_delay_ticks:
                continue

            fill_prob, exec_price = self._evaluate_fill_probability(
                order=order,
                best_bid=best_bid,
                best_ask=best_ask,
                last_trade_price=last_trade.price if last_trade else None,
                last_trade_side=last_trade.side if last_trade else Side.UNKNOWN,
            )
            if fill_prob <= 0.0:
                continue

            if self._rng.random() <= fill_prob:
                is_partial = (
                    order.remaining_qty > self.lot_size
                    and self._rng.random() < self.partial_fill_probability
                )
                if is_partial:
                    frac = Decimal(str(self._rng.uniform(0.3, 0.7)))
                    fill_qty = max(
                        self.lot_size,
                        round_to_lot(order.remaining_qty * frac, self.lot_size, mode="down"),
                    )
                    fill_qty = min(fill_qty, order.remaining_qty)
                else:
                    fill_qty = order.remaining_qty

                # Adverse slippage applies when order crosses aggressively or trades through
                slipped_px = self._apply_slippage(order.side, exec_price)
                fee = (fill_qty * slipped_px * Decimal(str(max(0.0, self.maker_fee_bps)))) / Decimal("10000")
                fee = fee.quantize(Decimal("0.000001"))

                exec_id = f"EXE-{snapshot.sequence_id:06d}-{self._exec_counter:06d}"
                self._exec_counter += 1
                fills.append(
                    FillEvent(
                        execution_id=exec_id,
                        order_id=order.order_id,
                        sequence_id=snapshot.sequence_id,
                        timestamp=snapshot.timestamp,
                        side=order.side,
                        price=slipped_px,
                        quantity=fill_qty,
                        fee=fee,
                        is_partial=(fill_qty < order.remaining_qty),
                    )
                )
                if fill_qty >= order.remaining_qty:
                    self._resting_orders.pop(order_id, None)

        return fills

    def _evaluate_fill_probability(
        self,
        order: Order,
        best_bid: Decimal,
        best_ask: Decimal,
        last_trade_price: Optional[Decimal],
        last_trade_side: Side,
    ) -> tuple[float, Decimal]:
        spread = max(self.tick_size, best_ask - best_bid)
        if order.side == Side.BUY:
            if order.price >= best_ask:
                return 0.98, best_ask
            if last_trade_price is not None and last_trade_price <= order.price:
                return 0.90, order.price
            dist_ticks = float((best_bid - order.price) / spread)
            if dist_ticks <= 0.0:
                boost = 0.20 if last_trade_side == Side.SELL else 0.0
                return min(0.95, self.base_fill_probability + boost), order.price
            if dist_ticks <= 2.5:
                prob = self.base_fill_probability * (0.45 ** dist_ticks)
                return prob, order.price
            return 0.0, order.price

        # SELL side
        if order.price <= best_bid:
            return 0.98, best_bid
        if last_trade_price is not None and last_trade_price >= order.price:
            return 0.90, order.price
        dist_ticks = float((order.price - best_ask) / spread)
        if dist_ticks <= 0.0:
            boost = 0.20 if last_trade_side == Side.BUY else 0.0
            return min(0.95, self.base_fill_probability + boost), order.price
        if dist_ticks <= 2.5:
            prob = self.base_fill_probability * (0.45 ** dist_ticks)
            return prob, order.price
        return 0.0, order.price

    def _apply_slippage(self, side: Side, price: Decimal) -> Decimal:
        if self.slippage_bps <= 0.0:
            return price
        slip_factor = Decimal(str(self.slippage_bps / 10000.0))
        if side == Side.BUY:
            raw = price * (Decimal("1") + slip_factor)
        else:
            raw = price * (Decimal("1") - slip_factor)
        return max(self.tick_size, raw.quantize(self.tick_size * Decimal("0.01")))


@dataclass(slots=True)
class YubiIntegrationAdapter(ExchangeAdapter):
    """
    Isolated placeholder adapter for future official Yubi tournament/exchange connectivity.

    NOTE: The supplied Yubi Engineering Campus Challenge PDF does not specify an external
    API endpoint, authentication protocol, or wire schema. No endpoints are invented here;
    methods raise NotImplementedError until official documentation is provided.
    """

    base_url: str = ""
    api_key: str = ""

    def submit_order(self, order: Order) -> tuple[bool, str]:
        raise NotImplementedError(
            "Official Yubi exchange API protocol is not specified in the challenge PDF. "
            "Use LocalSimulatorAdapter for deterministic simulation."
        )

    def cancel_order(self, order_id: str) -> bool:
        raise NotImplementedError("Official Yubi exchange API protocol is not yet specified.")

    def match_step(self, snapshot: MarketSnapshot) -> list[FillEvent]:
        raise NotImplementedError("Official Yubi exchange API protocol is not yet specified.")
