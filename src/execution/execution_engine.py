"""Independent execution engine coordinating orders, risk overrides, and venue fills."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Optional

from src.execution.adapters import ExchangeAdapter
from src.execution.fill_processor import FillEvent, FillProcessingResult, FillProcessor
from src.execution.order_manager import Order, OrderManager, OrderStatus
from src.market.market_data import MarketSnapshot
from src.risk.inventory import InventoryManager
from src.risk.risk_manager import OrderIntent, RiskDecision
from src.utils.logger import get_logger, log_event


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """Auditable execution lifecycle event for logs and dashboard event stream."""

    sequence_id: int
    timestamp: float
    event_type: str
    detail: str


@dataclass(slots=True)
class ExecutionEngine:
    """Coordinates OrderManager, ExchangeAdapter, and idempotent FillProcessor."""

    order_manager: OrderManager
    adapter: ExchangeAdapter
    fill_processor: FillProcessor = field(default_factory=FillProcessor)
    _events: list[ExecutionEvent] = field(default_factory=list)
    _logger: logging.Logger = field(default_factory=lambda: get_logger("yubi.execution"))

    def cancel_all_open(self, sequence_id: int, timestamp: float, reason: str = "Quote refresh") -> int:
        """Cancel all active orders both locally and at the venue adapter."""
        cancelled = 0
        for order in self.order_manager.active_orders():
            self.adapter.cancel_order(order.order_id)
            self.order_manager.transition(order.order_id, OrderStatus.CANCELLED, reason=reason)
            self._record_event(
                sequence_id,
                timestamp,
                "ORDER_CANCELLED",
                f"{order.order_id} ({order.side.value} {order.quantity}@{order.price}): {reason}",
            )
            cancelled += 1
        return cancelled

    def execute_risk_decision(
        self,
        decision: RiskDecision,
        sequence_id: int,
        timestamp: float,
        cancel_existing: bool = True,
    ) -> list[Order]:
        """Apply risk overrides, preserve matching resting orders, and submit new intents."""
        for inc in decision.incidents:
            self._record_event(
                sequence_id,
                timestamp,
                "RISK_ALERT",
                f"[{inc.rule}] {inc.reason} -> {inc.action_taken}",
            )

        for intent, reason in decision.rejected_orders:
            self._record_event(
                sequence_id,
                timestamp,
                "ORDER_REJECTED",
                f"{intent.side.value} {intent.quantity}@{intent.price}: {reason}",
            )

        if decision.kill_switch_active or decision.cancel_all_open:
            self.cancel_all_open(sequence_id, timestamp, reason="Risk override / kill switch")
            return []

        if not cancel_existing:
            submitted_orders: list[Order] = []
            for intent in decision.approved_orders:
                order = self._submit_intent(intent, sequence_id, timestamp)
                if order is not None:
                    submitted_orders.append(order)
            return submitted_orders

        # Selective quote refresh: keep resting orders that already match approved intents
        remaining_intents = list(decision.approved_orders)
        kept_orders: list[Order] = []
        for active in self.order_manager.active_orders():
            match_idx = next(
                (
                    idx
                    for idx, intent in enumerate(remaining_intents)
                    if intent.side == active.side
                    and intent.price == active.price
                    and intent.quantity == active.remaining_qty
                ),
                None,
            )
            if match_idx is not None:
                remaining_intents.pop(match_idx)
                kept_orders.append(active)
            else:
                self.adapter.cancel_order(active.order_id)
                self.order_manager.transition(active.order_id, OrderStatus.CANCELLED, reason="Quote refresh")
                self._record_event(
                    sequence_id,
                    timestamp,
                    "ORDER_CANCELLED",
                    f"{active.order_id} ({active.side.value} {active.quantity}@{active.price}): Quote refresh",
                )

        submitted_orders = list(kept_orders)
        for intent in remaining_intents:
            order = self._submit_intent(intent, sequence_id, timestamp)
            if order is not None:
                submitted_orders.append(order)
        return submitted_orders

    def _submit_intent(
        self,
        intent: OrderIntent,
        sequence_id: int,
        timestamp: float,
    ) -> Optional[Order]:
        order = self.order_manager.create_order(
            side=intent.side,
            price=intent.price,
            quantity=intent.quantity,
            sequence_id=sequence_id,
            timestamp=timestamp,
            rationale=intent.rationale,
        )
        self._record_event(
            sequence_id,
            timestamp,
            "ORDER_CREATED",
            f"{order.order_id} {order.side.value} {order.quantity}@{order.price}",
        )
        self.order_manager.transition(order.order_id, OrderStatus.SUBMITTED)
        accepted, msg = self.adapter.submit_order(order)
        if accepted:
            self.order_manager.transition(order.order_id, OrderStatus.OPEN)
            return order

        self.order_manager.transition(order.order_id, OrderStatus.REJECTED, reason=msg)
        self._record_event(sequence_id, timestamp, "ORDER_REJECTED", f"{order.order_id}: {msg}")
        return None

    def process_venue_fills(
        self,
        snapshot: MarketSnapshot,
        inventory: InventoryManager,
        injected_fills: Optional[list[FillEvent]] = None,
    ) -> list[tuple[FillEvent, FillProcessingResult]]:
        """Pull fills from adapter (plus any injected test fills) and process idempotently."""
        fills = self.adapter.match_step(snapshot)
        if injected_fills:
            fills.extend(injected_fills)

        results: list[tuple[FillEvent, FillProcessingResult]] = []
        for fill in fills:
            res = self.fill_processor.process_fill(fill, self.order_manager, inventory)
            if res.accepted:
                self._record_event(
                    fill.sequence_id,
                    fill.timestamp,
                    "ORDER_FILLED" if not fill.is_partial else "ORDER_PARTIAL_FILL",
                    f"{fill.execution_id} {fill.order_id} {fill.side.value} {fill.quantity}@{fill.price} fee={fill.fee}",
                )
            elif res.is_duplicate:
                self._record_event(
                    fill.sequence_id,
                    fill.timestamp,
                    "DUPLICATE_FILL_IGNORED",
                    res.reason,
                )
            else:
                self._record_event(
                    fill.sequence_id,
                    fill.timestamp,
                    "FILL_REJECTED",
                    res.reason,
                )
            results.append((fill, res))
        return results

    def _record_event(self, sequence_id: int, timestamp: float, event_type: str, detail: str) -> None:
        evt = ExecutionEvent(
            sequence_id=sequence_id,
            timestamp=timestamp,
            event_type=event_type,
            detail=detail,
        )
        self._events.append(evt)
        log_event(self._logger, logging.DEBUG, event_type, seq=sequence_id, detail=detail)

    @property
    def events(self) -> list[ExecutionEvent]:
        return list(self._events)
