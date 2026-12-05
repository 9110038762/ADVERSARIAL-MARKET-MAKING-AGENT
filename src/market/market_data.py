"""Market data domain models and strict feed validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
import math
from typing import Optional

from src.utils.validation import ValidationError, to_decimal


class Side(str, Enum):
    """Order or aggressive trade side."""

    BUY = "BUY"
    SELL = "SELL"
    UNKNOWN = "UNKNOWN"


class InvalidMarketDataError(ValidationError):
    """Raised when incoming market data violates structural or temporal invariants."""


@dataclass(frozen=True, slots=True)
class OrderBookLevel:
    """Single price-level entry in an L2 order book."""

    price: Decimal
    quantity: Decimal

    def __post_init__(self) -> None:
        price_dec = to_decimal(self.price, "level.price")
        qty_dec = to_decimal(self.quantity, "level.quantity")
        object.__setattr__(self, "price", price_dec)
        object.__setattr__(self, "quantity", qty_dec)
        if price_dec <= Decimal("0"):
            raise InvalidMarketDataError(f"Level price must be positive, got {price_dec}")
        if qty_dec < Decimal("0"):
            raise InvalidMarketDataError(f"Level quantity cannot be negative, got {qty_dec}")


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """Sequential market trade print."""

    sequence_id: int
    timestamp: float
    price: Decimal
    quantity: Decimal
    side: Side = Side.UNKNOWN
    trade_id: str = ""

    def __post_init__(self) -> None:
        if self.sequence_id < 0:
            raise InvalidMarketDataError(f"sequence_id must be >= 0, got {self.sequence_id}")
        if math.isnan(self.timestamp) or math.isinf(self.timestamp) or self.timestamp < 0.0:
            raise InvalidMarketDataError(f"Invalid trade timestamp: {self.timestamp}")
        price_dec = to_decimal(self.price, "trade.price")
        qty_dec = to_decimal(self.quantity, "trade.quantity")
        object.__setattr__(self, "price", price_dec)
        object.__setattr__(self, "quantity", qty_dec)
        if price_dec <= Decimal("0"):
            raise InvalidMarketDataError(f"Trade price must be positive, got {price_dec}")
        if qty_dec <= Decimal("0"):
            raise InvalidMarketDataError(f"Trade quantity must be positive, got {qty_dec}")


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Validated L1/L2 order book snapshot with optional trade print."""

    sequence_id: int
    timestamp: float
    symbol: str
    bids: tuple[OrderBookLevel, ...]
    asks: tuple[OrderBookLevel, ...]
    last_trade: Optional[TradeEvent] = None
    is_halted: bool = False
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        if self.sequence_id < 0:
            raise InvalidMarketDataError(f"sequence_id must be >= 0, got {self.sequence_id}")
        if math.isnan(self.timestamp) or math.isinf(self.timestamp) or self.timestamp < 0.0:
            raise InvalidMarketDataError(f"Invalid snapshot timestamp: {self.timestamp}")
        if not self.symbol or not self.symbol.strip():
            raise InvalidMarketDataError("Symbol must be a non-empty string")
        object.__setattr__(self, "bids", tuple(self.bids))
        object.__setattr__(self, "asks", tuple(self.asks))


@dataclass(slots=True)
class MarketDataValidator:
    """Stateful sequential feed validator preventing stale, duplicate, or crossed feeds."""

    min_price: Decimal = Decimal("0.01")
    max_price: Decimal = Decimal("1000000.0")
    stale_threshold_seconds: float = 5.0
    require_non_zero_top_qty: bool = True
    last_sequence_id: Optional[int] = None
    last_timestamp: Optional[float] = None
    seen_trade_ids: set[str] = field(default_factory=set)

    def validate(
        self,
        snapshot: MarketSnapshot,
        current_wall_time: Optional[float] = None,
    ) -> MarketSnapshot:
        """Validate ordering, price bounds, non-crossed book, and non-zero depth."""
        if self.last_sequence_id is not None:
            if snapshot.sequence_id == self.last_sequence_id:
                raise InvalidMarketDataError(
                    f"Duplicate market snapshot sequence_id={snapshot.sequence_id}"
                )
            if snapshot.sequence_id < self.last_sequence_id:
                raise InvalidMarketDataError(
                    f"Out-of-order sequence_id={snapshot.sequence_id} < {self.last_sequence_id}"
                )

        if self.last_timestamp is not None:
            if snapshot.timestamp < self.last_timestamp:
                raise InvalidMarketDataError(
                    f"Out-of-order timestamp={snapshot.timestamp} < {self.last_timestamp}"
                )

        if current_wall_time is not None:
            if (current_wall_time - snapshot.timestamp) > self.stale_threshold_seconds:
                raise InvalidMarketDataError(
                    f"Stale snapshot: age={current_wall_time - snapshot.timestamp:.3f}s "
                    f"> {self.stale_threshold_seconds}s"
                )

        if snapshot.is_halted:
            self._record_cursor(snapshot)
            return snapshot

        if not snapshot.bids or not snapshot.asks:
            raise InvalidMarketDataError("Empty bid or ask side on active market snapshot")

        prev_bid: Optional[Decimal] = None
        for level in snapshot.bids:
            self._validate_level(level)
            if prev_bid is not None and level.price >= prev_bid:
                raise InvalidMarketDataError("Bid levels must be strictly descending by price")
            prev_bid = level.price

        prev_ask: Optional[Decimal] = None
        for level in snapshot.asks:
            self._validate_level(level)
            if prev_ask is not None and level.price <= prev_ask:
                raise InvalidMarketDataError("Ask levels must be strictly ascending by price")
            prev_ask = level.price

        best_bid = snapshot.bids[0]
        best_ask = snapshot.asks[0]
        if best_bid.price >= best_ask.price:
            raise InvalidMarketDataError(
                f"Crossed or locked order book: best_bid={best_bid.price} >= best_ask={best_ask.price}"
            )

        if self.require_non_zero_top_qty and (
            best_bid.quantity <= Decimal("0") or best_ask.quantity <= Decimal("0")
        ):
            raise InvalidMarketDataError(
                f"Top-of-book quantity must be positive: bid={best_bid.quantity}, ask={best_ask.quantity}"
            )

        if snapshot.last_trade is not None:
            trade = snapshot.last_trade
            if trade.price < self.min_price or trade.price > self.max_price:
                raise InvalidMarketDataError(f"Trade price out of bounds: {trade.price}")
            if trade.trade_id:
                if trade.trade_id in self.seen_trade_ids:
                    raise InvalidMarketDataError(f"Duplicate trade_id={trade.trade_id}")
                self.seen_trade_ids.add(trade.trade_id)

        self._record_cursor(snapshot)
        return snapshot

    def _validate_level(self, level: OrderBookLevel) -> None:
        if level.price < self.min_price or level.price > self.max_price:
            raise InvalidMarketDataError(f"Level price out of bounds: {level.price}")
        if level.quantity <= Decimal("0"):
            raise InvalidMarketDataError(f"Active book level quantity must be > 0, got {level.quantity}")

    def _record_cursor(self, snapshot: MarketSnapshot) -> None:
        self.last_sequence_id = snapshot.sequence_id
        self.last_timestamp = snapshot.timestamp
