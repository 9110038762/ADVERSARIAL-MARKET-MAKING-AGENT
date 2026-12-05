"""Order lifecycle state machine and thread-safe order book registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
import threading
from typing import Optional

from src.market.market_data import Side
from src.utils.validation import ValidationError, is_tick_aligned, to_decimal


class OrderStatus(str, Enum):
    """Explicit lifecycle states for managed limit orders."""

    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


_ALLOWED_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    OrderStatus.CREATED: {OrderStatus.SUBMITTED, OrderStatus.REJECTED, OrderStatus.CANCELLED},
    OrderStatus.SUBMITTED: {
        OrderStatus.OPEN,
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
    },
    OrderStatus.OPEN: {
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
    },
    OrderStatus.PARTIALLY_FILLED: {
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
    },
    OrderStatus.FILLED: set(),
    OrderStatus.CANCELLED: set(),
    OrderStatus.REJECTED: set(),
}


@dataclass(slots=True)
class Order:
    """Mutable order entity governed by explicit state transitions."""

    order_id: str
    symbol: str
    side: Side
    price: Decimal
    quantity: Decimal
    created_seq: int
    created_ts: float
    status: OrderStatus = OrderStatus.CREATED
    filled_qty: Decimal = Decimal("0")
    avg_fill_price: Decimal = Decimal("0")
    reject_reason: str = ""
    rationale: str = ""

    @property
    def remaining_qty(self) -> Decimal:
        """Quantity still open on the venue."""
        return max(Decimal("0"), self.quantity - self.filled_qty)

    @property
    def is_active(self) -> bool:
        """True if order can still be filled or cancelled."""
        return self.status in (
            OrderStatus.CREATED,
            OrderStatus.SUBMITTED,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
        )


@dataclass(slots=True)
class OrderManager:
    """Thread-safe order registry enforcing tick/lot constraints and valid transitions."""

    symbol: str
    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal("1")
    min_order_qty: Decimal = Decimal("1")
    _next_id: int = 1
    _orders: dict[str, Order] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        self.lot_size = to_decimal(self.lot_size, "lot_size")
        self.min_order_qty = to_decimal(self.min_order_qty, "min_order_qty")

    def create_order(
        self,
        side: Side,
        price: Decimal,
        quantity: Decimal,
        sequence_id: int,
        timestamp: float,
        rationale: str = "",
    ) -> Order:
        """Validate and register a new order with a deterministic unique order ID."""
        px = to_decimal(price, "order.price")
        qty = to_decimal(quantity, "order.quantity")
        if side not in (Side.BUY, Side.SELL):
            raise ValidationError(f"Order side must be BUY or SELL, got {side}")
        if px <= Decimal("0") or not is_tick_aligned(px, self.tick_size):
            raise ValidationError(f"Order price {px} must be positive and aligned to tick {self.tick_size}")
        if qty < self.min_order_qty or (qty % self.lot_size) != Decimal("0"):
            raise ValidationError(
                f"Order quantity {qty} must be >= {self.min_order_qty} and aligned to lot {self.lot_size}"
            )

        with self._lock:
            oid = f"ORD-{sequence_id:06d}-{self._next_id:06d}"
            self._next_id += 1
            order = Order(
                order_id=oid,
                symbol=self.symbol,
                side=side,
                price=px,
                quantity=qty,
                created_seq=sequence_id,
                created_ts=timestamp,
                rationale=rationale,
            )
            self._orders[oid] = order
            return order

    def transition(self, order_id: str, new_status: OrderStatus, reason: str = "") -> Order:
        """Transition an order to a valid next lifecycle state."""
        with self._lock:
            order = self._get_or_raise(order_id)
            if new_status not in _ALLOWED_TRANSITIONS[order.status]:
                raise ValidationError(
                    f"Illegal transition for {order_id}: {order.status.value} -> {new_status.value}"
                )
            order.status = new_status
            if new_status == OrderStatus.REJECTED and reason:
                order.reject_reason = reason
            return order

    def modify_order(
        self,
        order_id: str,
        new_price: Optional[Decimal] = None,
        new_quantity: Optional[Decimal] = None,
    ) -> Order:
        """Modify price or remaining quantity of an active open order."""
        with self._lock:
            order = self._get_or_raise(order_id)
            if not order.is_active:
                raise ValidationError(f"Cannot modify terminal order {order_id} ({order.status.value})")
            if new_price is not None:
                px = to_decimal(new_price, "new_price")
                if px <= Decimal("0") or not is_tick_aligned(px, self.tick_size):
                    raise ValidationError(f"Modified price {px} not aligned to tick {self.tick_size}")
                order.price = px
            if new_quantity is not None:
                qty = to_decimal(new_quantity, "new_quantity")
                if qty < order.filled_qty or qty < self.min_order_qty or (qty % self.lot_size) != Decimal("0"):
                    raise ValidationError(f"Invalid modified quantity {qty} for filled {order.filled_qty}")
                order.quantity = qty
                if order.filled_qty == order.quantity:
                    order.status = OrderStatus.FILLED
            return order

    def apply_fill_to_order(self, order_id: str, fill_qty: Decimal, fill_price: Decimal) -> Order:
        """Record a validated fill against an order and update its lifecycle status."""
        qty = to_decimal(fill_qty, "fill_qty")
        px = to_decimal(fill_price, "fill_price")
        with self._lock:
            order = self._get_or_raise(order_id)
            if not order.is_active:
                raise ValidationError(f"Cannot fill non-active order {order_id} ({order.status.value})")
            if qty <= Decimal("0"):
                raise ValidationError(f"Fill qty must be positive, got {qty}")
            if qty > order.remaining_qty:
                raise ValidationError(
                    f"Overfill on {order_id}: fill_qty={qty} > remaining_qty={order.remaining_qty}"
                )

            prev_notional = order.filled_qty * order.avg_fill_price
            new_filled = order.filled_qty + qty
            order.avg_fill_price = (prev_notional + qty * px) / new_filled
            order.filled_qty = new_filled
            order.status = (
                OrderStatus.FILLED if order.filled_qty == order.quantity else OrderStatus.PARTIALLY_FILLED
            )
            return order

    def get_order(self, order_id: str) -> Optional[Order]:
        with self._lock:
            return self._orders.get(order_id)

    def active_orders(self) -> list[Order]:
        with self._lock:
            return [o for o in self._orders.values() if o.is_active]

    def open_exposure_quantities(self) -> tuple[Decimal, Decimal]:
        """Return (open_buy_remaining_qty, open_sell_remaining_qty)."""
        with self._lock:
            buy_q = sum(
                (o.remaining_qty for o in self._orders.values() if o.is_active and o.side == Side.BUY),
                Decimal("0"),
            )
            sell_q = sum(
                (o.remaining_qty for o in self._orders.values() if o.is_active and o.side == Side.SELL),
                Decimal("0"),
            )
            return buy_q, sell_q

    def all_orders(self) -> list[Order]:
        with self._lock:
            return list(self._orders.values())

    def _get_or_raise(self, order_id: str) -> Order:
        order = self._orders.get(order_id)
        if order is None:
            raise ValidationError(f"Unknown order_id: {order_id}")
        return order
