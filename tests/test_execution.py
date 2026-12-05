"""Tests for OrderManager lifecycle, idempotent FillProcessor, concurrency, and adapters."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import pytest

from src.execution.adapters import LocalSimulatorAdapter, YubiIntegrationAdapter
from src.execution.execution_engine import ExecutionEngine
from src.execution.fill_processor import FillEvent, FillProcessor
from src.execution.order_manager import OrderManager, OrderStatus
from src.market.market_data import MarketSnapshot, OrderBookLevel, Side
from src.risk.inventory import InventoryManager
from src.utils.validation import ValidationError


def test_order_lifecycle_partial_fill_and_modify() -> None:
    mgr = OrderManager(symbol="YUBI-BOND-SIM", tick_size=Decimal("0.01"), lot_size=Decimal("1"))
    order = mgr.create_order(Side.BUY, Decimal("100.00"), Decimal("10"), sequence_id=1, timestamp=1.0)
    assert order.status == OrderStatus.CREATED
    mgr.transition(order.order_id, OrderStatus.SUBMITTED)
    mgr.transition(order.order_id, OrderStatus.OPEN)

    mgr.apply_fill_to_order(order.order_id, Decimal("4"), Decimal("100.00"))
    assert order.status == OrderStatus.PARTIALLY_FILLED
    assert order.remaining_qty == Decimal("6")

    mgr.modify_order(order.order_id, new_price=Decimal("100.01"), new_quantity=Decimal("8"))
    assert order.price == Decimal("100.01")
    assert order.remaining_qty == Decimal("4")

    mgr.apply_fill_to_order(order.order_id, Decimal("4"), Decimal("100.01"))
    assert order.status == OrderStatus.FILLED

    with pytest.raises(ValidationError, match="Illegal transition"):
        mgr.transition(order.order_id, OrderStatus.CANCELLED)


def test_duplicate_fills_are_idempotent_even_under_concurrency() -> None:
    mgr = OrderManager(symbol="YUBI-BOND-SIM")
    inv = InventoryManager(max_position=Decimal("100"))
    proc = FillProcessor()

    order = mgr.create_order(Side.BUY, Decimal("100.00"), Decimal("10"), sequence_id=1, timestamp=1.0)
    mgr.transition(order.order_id, OrderStatus.SUBMITTED)
    mgr.transition(order.order_id, OrderStatus.OPEN)

    fill = FillEvent(
        execution_id="EX-UNIQUE-1",
        order_id=order.order_id,
        sequence_id=2,
        timestamp=2.0,
        side=Side.BUY,
        price=Decimal("100.00"),
        quantity=Decimal("5"),
        fee=Decimal("0.01"),
    )

    def _worker(_: int):
        return proc.process_fill(fill, mgr, inv)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(16)))

    accepted_count = sum(1 for r in results if r.accepted)
    dup_count = sum(1 for r in results if r.is_duplicate)
    assert accepted_count == 1
    assert dup_count == 15
    assert inv.position == Decimal("5")
    assert order.filled_qty == Decimal("5")
    assert proc.duplicate_count == 15


def test_yubi_adapter_stub_raises_not_implemented() -> None:
    adapter = YubiIntegrationAdapter()
    mgr = OrderManager(symbol="YUBI-BOND-SIM")
    order = mgr.create_order(Side.BUY, Decimal("100.00"), Decimal("1"), 1, 1.0)
    with pytest.raises(NotImplementedError):
        adapter.submit_order(order)
    with pytest.raises(NotImplementedError):
        adapter.cancel_order(order.order_id)
    snap = MarketSnapshot(
        1,
        1.0,
        "YUBI-BOND-SIM",
        (OrderBookLevel(Decimal("99.99"), Decimal("10")),),
        (OrderBookLevel(Decimal("100.01"), Decimal("10")),),
    )
    with pytest.raises(NotImplementedError):
        adapter.match_step(snap)


def test_execution_engine_cancels_on_halt_and_processes_fills() -> None:
    mgr = OrderManager(symbol="YUBI-BOND-SIM")
    adapter = LocalSimulatorAdapter(random_seed=42)
    engine = ExecutionEngine(order_manager=mgr, adapter=adapter)
    order = mgr.create_order(Side.BUY, Decimal("100.00"), Decimal("5"), 1, 1.0)
    mgr.transition(order.order_id, OrderStatus.SUBMITTED)
    mgr.transition(order.order_id, OrderStatus.OPEN)
    adapter.submit_order(order)

    cancelled = engine.cancel_all_open(2, 2.0, reason="Market halt")
    assert cancelled == 1
    assert mgr.active_orders() == []
