"""Tests for PnLLedger mark-to-market accounting reconciliation and metrics."""

from decimal import Decimal
import pytest

from src.analytics.metrics import compute_metrics
from src.analytics.pnl import PnLLedger
from src.execution.fill_processor import FillEvent
from src.market.market_data import Side
from src.risk.inventory import InventoryManager


def test_pnl_ledger_reconciles_exactly_across_fills_and_marks() -> None:
    inv = InventoryManager(max_position=Decimal("100"))
    ledger = PnLLedger()

    fills = [
        FillEvent("E1", "O1", 1, 1.0, Side.BUY, Decimal("100.00"), Decimal("10"), Decimal("0.50")),
        FillEvent("E2", "O2", 2, 2.0, Side.BUY, Decimal("101.00"), Decimal("10"), Decimal("0.50")),
        FillEvent("E3", "O3", 3, 3.0, Side.SELL, Decimal("102.50"), Decimal("15"), Decimal("0.75")),
        FillEvent("E4", "O4", 4, 4.0, Side.SELL, Decimal("99.50"), Decimal("10"), Decimal("0.50")),
    ]
    marks = [Decimal("100.50"), Decimal("101.20"), Decimal("102.50"), Decimal("99.20")]

    for f, m in zip(fills, marks):
        inv.apply_fill(f.side, f.quantity, f.price, f.fee)
        ledger.record_fill(f)
        snap = ledger.record_mark(f.sequence_id, f.timestamp, m, inv)
        assert ledger.verify_reconciliation(m, inv) == Decimal("0")
        assert snap.net_pnl == snap.equity_from_cash

    metrics = compute_metrics(
        pnl_history=ledger.history,
        orders=[],
        fills=fills,
        max_position=100.0,
        adverse_selection_cost=0.0,
        duplicate_fills_blocked=0,
        risk_incidents=0,
        decision_latencies_ns=[10000, 20000, 30000],
    )
    assert metrics.total_fills == 4
    assert metrics.total_fees == pytest.approx(2.25)
    assert metrics.net_pnl == pytest.approx(float(ledger.history[-1].net_pnl))
