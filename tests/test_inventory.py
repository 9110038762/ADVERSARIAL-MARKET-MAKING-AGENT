"""Tests for InventoryManager position, P&L basis, and exposure limit enforcement."""

from decimal import Decimal
import pytest

from src.market.market_data import Side
from src.risk.inventory import InventoryManager
from src.utils.validation import ValidationError


def test_inventory_wac_and_realized_pnl_on_round_trip() -> None:
    inv = InventoryManager(max_position=Decimal("50"))
    inv.apply_fill(Side.BUY, Decimal("10"), Decimal("100.00"), fee=Decimal("0.05"))
    inv.apply_fill(Side.BUY, Decimal("10"), Decimal("102.00"), fee=Decimal("0.05"))
    assert inv.position == Decimal("20")
    assert inv.avg_entry_price == Decimal("101.00")

    realized = inv.apply_fill(Side.SELL, Decimal("15"), Decimal("103.00"), fee=Decimal("0.05"))
    assert realized == Decimal("30.00")
    assert inv.position == Decimal("5")
    assert inv.avg_entry_price == Decimal("101.00")
    assert inv.unrealized_pnl(Decimal("104.00")) == Decimal("15.00")
    assert inv.net_pnl(Decimal("104.00")) == Decimal("44.85")


def test_inventory_position_flip_resets_entry_basis() -> None:
    inv = InventoryManager(max_position=Decimal("50"))
    inv.apply_fill(Side.BUY, Decimal("10"), Decimal("100.00"))
    realized = inv.apply_fill(Side.SELL, Decimal("15"), Decimal("102.00"))
    assert realized == Decimal("20.00")
    assert inv.position == Decimal("-5")
    assert inv.avg_entry_price == Decimal("102.00")


def test_inventory_blocks_position_and_notional_breaches() -> None:
    inv = InventoryManager(
        max_position=Decimal("20"),
        max_notional_exposure=Decimal("1500.00"),
        max_gross_exposure=Decimal("2000.00"),
    )
    ok, _ = inv.can_accommodate(Side.BUY, Decimal("10"), Decimal("100.00"))
    assert ok is True

    inv.apply_fill(Side.BUY, Decimal("12"), Decimal("100.00"))
    ok_qty, reason_qty = inv.can_accommodate(Side.BUY, Decimal("10"), Decimal("100.00"))
    assert ok_qty is False and reason_qty is not None

    # 12 + 4 = 16 <= 20 qty, but 16 * 100 = 1600 > 1500 notional limit
    ok_notional, reason_notional = inv.can_accommodate(Side.BUY, Decimal("4"), Decimal("100.00"))
    assert ok_notional is False and "notional" in (reason_notional or "").lower()

    with pytest.raises(ValidationError):
        inv.apply_fill(Side.BUY, Decimal("10"), Decimal("100.00"))
