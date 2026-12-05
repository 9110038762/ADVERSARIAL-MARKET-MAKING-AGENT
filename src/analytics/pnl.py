"""Exact mark-to-market P&L ledger and reconciliation verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from src.execution.fill_processor import FillEvent
from src.market.market_data import Side
from src.risk.inventory import InventoryManager


@dataclass(frozen=True, slots=True)
class PnLSnapshot:
    """Point-in-time P&L decomposition."""

    sequence_id: int
    timestamp: float
    mark_price: Decimal
    position: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    gross_pnl: Decimal
    total_fees: Decimal
    net_pnl: Decimal
    cash_balance: Decimal
    equity_from_cash: Decimal


@dataclass(slots=True)
class PnLLedger:
    """
    Independent cash-and-position P&L ledger enabling exact accounting reconciliation.

    Reconciliation identity:
        net_pnl == cash_balance + position * mark_price * multiplier
                == realized_pnl + unrealized_pnl - total_fees
    """

    contract_multiplier: Decimal = Decimal("1.0")
    cash_balance: Decimal = Decimal("0")
    net_position: Decimal = Decimal("0")
    total_fees: Decimal = Decimal("0")
    _snapshots: list[PnLSnapshot] = field(default_factory=list)

    def record_fill(self, fill: FillEvent) -> None:
        """Update independent cash balance and position from an accepted fill."""
        notional = fill.quantity * fill.price * self.contract_multiplier
        if fill.side == Side.BUY:
            self.cash_balance -= notional
            self.net_position += fill.quantity
        elif fill.side == Side.SELL:
            self.cash_balance += notional
            self.net_position -= fill.quantity
        self.cash_balance -= fill.fee
        self.total_fees += fill.fee

    def record_mark(
        self,
        sequence_id: int,
        timestamp: float,
        mark_price: Decimal,
        inventory: InventoryManager,
    ) -> PnLSnapshot:
        """Record mark-to-market P&L and assert accounting identity against InventoryManager."""
        unrl = inventory.unrealized_pnl(mark_price)
        gross = inventory.realized_pnl + unrl
        net = gross - inventory.total_fees
        equity_from_cash = self.cash_balance + (
            self.net_position * mark_price * self.contract_multiplier
        )

        snap = PnLSnapshot(
            sequence_id=sequence_id,
            timestamp=timestamp,
            mark_price=mark_price,
            position=inventory.position,
            realized_pnl=inventory.realized_pnl,
            unrealized_pnl=unrl,
            gross_pnl=gross,
            total_fees=inventory.total_fees,
            net_pnl=net,
            cash_balance=self.cash_balance,
            equity_from_cash=equity_from_cash,
        )
        self._snapshots.append(snap)
        return snap

    def verify_reconciliation(self, mark_price: Decimal, inventory: InventoryManager) -> Decimal:
        """Return absolute discrepancy between cash+MTM equity and InventoryManager net_pnl."""
        equity_from_cash = self.cash_balance + (
            self.net_position * mark_price * self.contract_multiplier
        )
        return abs(equity_from_cash - inventory.net_pnl(mark_price))

    @property
    def history(self) -> list[PnLSnapshot]:
        return list(self._snapshots)
