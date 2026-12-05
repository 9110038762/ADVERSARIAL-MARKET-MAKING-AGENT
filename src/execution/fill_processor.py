"""Idempotent fill processor preventing duplicate execution double-counting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import threading

from src.execution.order_manager import OrderManager
from src.market.market_data import Side
from src.risk.inventory import InventoryManager
from src.utils.validation import ValidationError, to_decimal


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Venue fill notification identified by an idempotency key (`execution_id`)."""

    execution_id: str
    order_id: str
    sequence_id: int
    timestamp: float
    side: Side
    price: Decimal
    quantity: Decimal
    fee: Decimal = Decimal("0")
    is_partial: bool = False

    def __post_init__(self) -> None:
        if not self.execution_id or not self.execution_id.strip():
            raise ValidationError("execution_id is required for idempotent fill processing")
        object.__setattr__(self, "price", to_decimal(self.price, "fill.price"))
        object.__setattr__(self, "quantity", to_decimal(self.quantity, "fill.quantity"))
        object.__setattr__(self, "fee", to_decimal(self.fee, "fill.fee"))
        if self.price <= Decimal("0") or self.quantity <= Decimal("0"):
            raise ValidationError("Fill price and quantity must be positive")
        if self.fee < Decimal("0"):
            raise ValidationError("Fill fee cannot be negative")


@dataclass(frozen=True, slots=True)
class FillProcessingResult:
    """Outcome of processing a fill message."""

    accepted: bool
    is_duplicate: bool
    realized_pnl_delta: Decimal
    reason: str = ""


@dataclass(slots=True)
class FillProcessor:
    """Processes fills exactly once using execution_id deduplication and locking."""

    _seen_execution_ids: set[str] = field(default_factory=set)
    _processed_fills: list[FillEvent] = field(default_factory=list)
    _duplicate_count: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def process_fill(
        self,
        fill: FillEvent,
        order_manager: OrderManager,
        inventory: InventoryManager,
    ) -> FillProcessingResult:
        """Apply a fill atomically to OrderManager and InventoryManager exactly once."""
        with self._lock:
            if fill.execution_id in self._seen_execution_ids:
                self._duplicate_count += 1
                return FillProcessingResult(
                    accepted=False,
                    is_duplicate=True,
                    realized_pnl_delta=Decimal("0"),
                    reason=f"Duplicate execution_id={fill.execution_id} ignored",
                )

            order = order_manager.get_order(fill.order_id)
            if order is None:
                return FillProcessingResult(
                    accepted=False,
                    is_duplicate=False,
                    realized_pnl_delta=Decimal("0"),
                    reason=f"Unknown order_id={fill.order_id}",
                )
            if order.side != fill.side:
                return FillProcessingResult(
                    accepted=False,
                    is_duplicate=False,
                    realized_pnl_delta=Decimal("0"),
                    reason=f"Side mismatch on {fill.order_id}: {fill.side} != {order.side}",
                )

            order_manager.apply_fill_to_order(fill.order_id, fill.quantity, fill.price)
            realized_delta = inventory.apply_fill(
                side=fill.side,
                quantity=fill.quantity,
                price=fill.price,
                fee=fill.fee,
            )
            self._seen_execution_ids.add(fill.execution_id)
            self._processed_fills.append(fill)

            return FillProcessingResult(
                accepted=True,
                is_duplicate=False,
                realized_pnl_delta=realized_delta,
                reason="OK",
            )

    @property
    def processed_fills(self) -> list[FillEvent]:
        with self._lock:
            return list(self._processed_fills)

    @property
    def duplicate_count(self) -> int:
        with self._lock:
            return self._duplicate_count
