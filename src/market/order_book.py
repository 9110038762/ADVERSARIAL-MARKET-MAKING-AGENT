"""Order book abstraction and L1/L2 microstructure calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

from src.market.market_data import (
    InvalidMarketDataError,
    MarketDataValidator,
    MarketSnapshot,
    OrderBookLevel,
    TradeEvent,
)


@dataclass(slots=True)
class OrderBook:
    """Maintains validated L2 bids/asks and computes exact and statistical book metrics."""

    symbol: str
    max_depth: int = 5
    validator: MarketDataValidator = field(default_factory=MarketDataValidator)
    _current_snapshot: Optional[MarketSnapshot] = None
    _trade_history: list[TradeEvent] = field(default_factory=list)

    def update(
        self,
        snapshot: MarketSnapshot,
        current_wall_time: Optional[float] = None,
    ) -> MarketSnapshot:
        """Validate and apply a new order-book snapshot."""
        if snapshot.symbol != self.symbol:
            raise InvalidMarketDataError(
                f"Snapshot symbol {snapshot.symbol!r} does not match book {self.symbol!r}"
            )
        validated = self.validator.validate(snapshot, current_wall_time=current_wall_time)
        self._current_snapshot = validated
        if validated.last_trade is not None:
            self._trade_history.append(validated.last_trade)
        return validated

    @property
    def has_valid_book(self) -> bool:
        """Return True when an active, non-halted, two-sided book is present."""
        snap = self._current_snapshot
        return snap is not None and (not snap.is_halted) and bool(snap.bids) and bool(snap.asks)

    @property
    def current_snapshot(self) -> Optional[MarketSnapshot]:
        """Return the latest validated snapshot."""
        return self._current_snapshot

    @property
    def bids(self) -> tuple[OrderBookLevel, ...]:
        """Return current bid levels capped to max_depth."""
        if self._current_snapshot is None:
            return ()
        return self._current_snapshot.bids[: self.max_depth]

    @property
    def asks(self) -> tuple[OrderBookLevel, ...]:
        """Return current ask levels capped to max_depth."""
        if self._current_snapshot is None:
            return ()
        return self._current_snapshot.asks[: self.max_depth]

    @property
    def best_bid(self) -> Decimal:
        self._require_active_book()
        return self._current_snapshot.bids[0].price  # type: ignore[union-attr]

    @property
    def best_ask(self) -> Decimal:
        self._require_active_book()
        return self._current_snapshot.asks[0].price  # type: ignore[union-attr]

    @property
    def best_bid_qty(self) -> Decimal:
        self._require_active_book()
        return self._current_snapshot.bids[0].quantity  # type: ignore[union-attr]

    @property
    def best_ask_qty(self) -> Decimal:
        self._require_active_book()
        return self._current_snapshot.asks[0].quantity  # type: ignore[union-attr]

    def mid_price(self) -> Decimal:
        """Compute M = (Best Bid + Best Ask) / 2."""
        return (self.best_bid + self.best_ask) / Decimal("2")

    def spread(self) -> Decimal:
        """Compute Best Ask - Best Bid."""
        return self.best_ask - self.best_bid

    def spread_bps(self) -> float:
        """Compute spread in basis points relative to mid-price."""
        mid = self.mid_price()
        if mid <= Decimal("0"):
            raise InvalidMarketDataError("Mid price must be positive for spread_bps")
        return float((self.spread() / mid) * Decimal("10000"))

    def order_book_imbalance(self) -> float:
        """Compute top-of-book imbalance I = (BidQty - AskQty) / (BidQty + AskQty)."""
        bid_q = self.best_bid_qty
        ask_q = self.best_ask_qty
        denom = bid_q + ask_q
        if denom <= Decimal("0"):
            return 0.0
        return float((bid_q - ask_q) / denom)

    def weighted_mid_price(self) -> Decimal:
        """Compute WM = (BestAsk * BidQty + BestBid * AskQty) / (BidQty + AskQty)."""
        bid_q = self.best_bid_qty
        ask_q = self.best_ask_qty
        denom = bid_q + ask_q
        if denom <= Decimal("0"):
            return self.mid_price()
        numerator = (self.best_ask * bid_q) + (self.best_bid * ask_q)
        return numerator / denom

    def multi_level_imbalance(self, levels: Optional[int] = None) -> float:
        """Compute distance-weighted imbalance across up to N book levels."""
        self._require_active_book()
        depth = min(levels or self.max_depth, len(self.bids), len(self.asks))
        if depth <= 0:
            return 0.0
        weighted_diff = 0.0
        weighted_sum = 0.0
        for idx in range(depth):
            weight = 1.0 / (idx + 1)
            b_qty = float(self.bids[idx].quantity)
            a_qty = float(self.asks[idx].quantity)
            weighted_diff += weight * (b_qty - a_qty)
            weighted_sum += weight * (b_qty + a_qty)
        if weighted_sum <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, weighted_diff / weighted_sum))

    def total_depth(self, levels: Optional[int] = None) -> tuple[Decimal, Decimal]:
        """Return cumulative (bid_depth, ask_depth) across top N levels."""
        if not self.has_valid_book:
            return Decimal("0"), Decimal("0")
        depth = levels or self.max_depth
        bid_sum = sum((lvl.quantity for lvl in self.bids[:depth]), Decimal("0"))
        ask_sum = sum((lvl.quantity for lvl in self.asks[:depth]), Decimal("0"))
        return bid_sum, ask_sum

    @property
    def recent_trades(self) -> list[TradeEvent]:
        """Return copy of recorded validated trades."""
        return list(self._trade_history)

    def _require_active_book(self) -> None:
        if not self.has_valid_book:
            raise InvalidMarketDataError(f"OrderBook for {self.symbol} has no active two-sided market")
