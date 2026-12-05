"""Quantitative performance metrics and exact metric definitions."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.analytics.pnl import PnLSnapshot
from src.execution.fill_processor import FillEvent
from src.execution.order_manager import Order, OrderStatus
from src.market.market_data import Side


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Comprehensive strategy performance, risk, and execution telemetry."""

    gross_pnl: float
    net_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    sharpe_ratio: float
    max_drawdown: float
    fill_rate: float
    win_rate: float
    avg_spread_captured_bps: float
    inventory_utilization_avg: float
    inventory_volatility: float
    adverse_selection_cost: float
    order_rejection_rate: float
    total_orders: int
    total_fills: int
    duplicate_fills_blocked: int
    risk_incidents: int
    avg_decision_latency_us: float
    p95_decision_latency_us: float
    p99_decision_latency_us: float


def compute_metrics(
    pnl_history: list[PnLSnapshot],
    orders: list[Order],
    fills: list[FillEvent],
    max_position: float,
    adverse_selection_cost: float,
    duplicate_fills_blocked: int,
    risk_incidents: int,
    decision_latencies_ns: list[int],
    periods_per_year: float = 252.0,
) -> PerformanceMetrics:
    """
    Compute standardized quantitative metrics from completed simulation traces.

    Metric Definitions:
        - Gross P&L: realized + unrealized P&L prior to transaction fees.
        - Net P&L: Gross P&L minus cumulative maker/taker fees.
        - Sharpe Ratio: (mean(dEquity) / std(dEquity, ddof=1)) * sqrt(periods_per_year)
          using per-step dollar mark-to-market equity changes (returns 0.0 if std == 0).
        - Max Drawdown: maximum peak-to-trough decline in Net P&L curve.
        - Fill Rate: filled_orders_count / submitted_non_rejected_orders_count.
        - Win Rate: fraction of round-trip / post-fill positive P&L steps or profitable fills.
        - Average Spread Captured (bps): mean signed fill edge relative to concurrent mark price.
        - Order Rejection Rate: rejected_orders / total_orders.
    """
    if pnl_history:
        last = pnl_history[-1]
        gross_pnl = float(last.gross_pnl)
        net_pnl = float(last.net_pnl)
        realized_pnl = float(last.realized_pnl)
        unrealized_pnl = float(last.unrealized_pnl)
        total_fees = float(last.total_fees)

        equities = np.array([float(s.net_pnl) for s in pnl_history], dtype=float)
        diffs = np.diff(equities)
        if len(diffs) >= 2 and float(np.std(diffs, ddof=1)) > 1e-12:
            sharpe = float((np.mean(diffs) / np.std(diffs, ddof=1)) * math.sqrt(periods_per_year))
        else:
            sharpe = 0.0

        running_peak = np.maximum.accumulate(np.maximum(0.0, equities))
        drawdowns = running_peak - equities
        max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

        positions = np.array([float(s.position) for s in pnl_history], dtype=float)
        inv_util_avg = float(np.mean(np.abs(positions) / max(1e-9, max_position)))
        inv_vol = float(np.std(positions, ddof=1)) if len(positions) >= 2 else 0.0
    else:
        gross_pnl = net_pnl = realized_pnl = unrealized_pnl = total_fees = 0.0
        sharpe = max_dd = inv_util_avg = inv_vol = 0.0

    total_orders = len(orders)
    rejected_orders = sum(1 for o in orders if o.status == OrderStatus.REJECTED)
    active_submitted = max(0, total_orders - rejected_orders)
    filled_orders = sum(
        1 for o in orders if o.status in (OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED)
    )
    fill_rate = (filled_orders / active_submitted) if active_submitted > 0 else 0.0
    rejection_rate = (rejected_orders / total_orders) if total_orders > 0 else 0.0

    # Win rate measured over non-zero equity steps (realized + MTM change > 0)
    if len(pnl_history) >= 2:
        eq = np.array([float(s.net_pnl) for s in pnl_history], dtype=float)
        step_deltas = np.diff(eq)
        nonzero = step_deltas[np.abs(step_deltas) > 1e-12]
        win_rate = float(np.mean(nonzero > 0.0)) if len(nonzero) > 0 else 0.0
    else:
        win_rate = 0.0

    # Average spread edge captured per fill vs concurrent mark price
    mark_by_seq = {s.sequence_id: float(s.mark_price) for s in pnl_history}
    captured_bps: list[float] = []
    for f in fills:
        m = mark_by_seq.get(f.sequence_id)
        if m and m > 0.0:
            fp = float(f.price)
            edge = (m - fp) / m if f.side == Side.BUY else (fp - m) / m
            captured_bps.append(edge * 10000.0)
    avg_spread_bps = float(np.mean(captured_bps)) if captured_bps else 0.0

    if decision_latencies_ns:
        lat_us = np.array(decision_latencies_ns, dtype=float) / 1000.0
        avg_lat = float(np.mean(lat_us))
        p95_lat = float(np.percentile(lat_us, 95))
        p99_lat = float(np.percentile(lat_us, 99))
    else:
        avg_lat = p95_lat = p99_lat = 0.0

    return PerformanceMetrics(
        gross_pnl=gross_pnl,
        net_pnl=net_pnl,
        realized_pnl=realized_pnl,
        unrealized_pnl=unrealized_pnl,
        total_fees=total_fees,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        fill_rate=fill_rate,
        win_rate=win_rate,
        avg_spread_captured_bps=avg_spread_bps,
        inventory_utilization_avg=inv_util_avg,
        inventory_volatility=inv_vol,
        adverse_selection_cost=adverse_selection_cost,
        order_rejection_rate=rejection_rate,
        total_orders=total_orders,
        total_fills=len(fills),
        duplicate_fills_blocked=duplicate_fills_blocked,
        risk_incidents=risk_incidents,
        avg_decision_latency_us=avg_lat,
        p95_decision_latency_us=p95_lat,
        p99_decision_latency_us=p99_lat,
    )
