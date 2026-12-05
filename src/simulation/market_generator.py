"""Deterministic synthetic L1/L2 market data generator and CSV loader."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.market.market_data import MarketSnapshot, OrderBookLevel, Side, TradeEvent
from src.utils.validation import round_to_tick, to_decimal


@dataclass(frozen=True, slots=True)
class GeneratedStep:
    """Single synthetic market step paired with ground-truth regime/toxicity labels."""

    snapshot: MarketSnapshot
    regime_label: str
    is_toxic_ground_truth: bool


def generate_synthetic_market(
    num_steps: int = 1000,
    seed: int = 42,
    symbol: str = "YUBI-BOND-SIM",
    initial_price: Decimal = Decimal("100.00"),
    tick_size: Decimal = Decimal("0.01"),
    dt_seconds: float = 1.0,
    scenario: str = "mixed_realistic",
    depth_levels: int = 5,
) -> list[GeneratedStep]:
    """
    Generate a deterministic synthetic order-book + trade sequence.

    All outputs are explicitly tagged `is_synthetic=True`.
    """
    rng = np.random.default_rng(seed)
    tick = to_decimal(tick_size, "tick_size")
    mid = float(to_decimal(initial_price, "initial_price"))
    anchor_mid = mid

    steps: list[GeneratedStep] = []
    base_ts = 1700000000.0

    for t in range(num_steps):
        seq = t + 1
        ts = base_ts + (t * dt_seconds)
        is_halted = False
        is_toxic = False
        regime_label = scenario.upper()

        # Default normal parameters
        sigma_step = 0.0008
        drift = 0.0
        spread_ticks = 2
        bid_top_qty = float(rng.integers(25, 65))
        ask_top_qty = float(rng.integers(25, 65))
        trade_side = Side.BUY if rng.random() < 0.5 else Side.SELL
        trade_qty = float(rng.integers(2, 12))

        if scenario == "normal":
            drift = 0.005 * (anchor_mid - mid) / anchor_mid

        elif scenario == "trending_up":
            drift = 0.0009
            trade_side = Side.BUY if rng.random() < 0.72 else Side.SELL
            bid_top_qty *= 1.4

        elif scenario == "trending_down":
            drift = -0.0009
            trade_side = Side.SELL if rng.random() < 0.72 else Side.BUY
            ask_top_qty *= 1.4

        elif scenario == "mean_reverting":
            drift = 0.08 * (anchor_mid - mid) / anchor_mid
            sigma_step = 0.0010

        elif scenario == "high_volatility":
            sigma_step = 0.0065
            spread_ticks = int(rng.integers(4, 10))

        elif scenario == "sudden_jump_up":
            if t == num_steps // 3:
                drift = 0.035
                spread_ticks = 8
                is_toxic = True
            elif num_steps // 3 < t < (num_steps // 3) + 15:
                drift = 0.0015
                sigma_step = 0.003
                trade_side = Side.BUY
                is_toxic = True

        elif scenario == "sudden_jump_down":
            if t == num_steps // 3:
                drift = -0.035
                spread_ticks = 8
                is_toxic = True
            elif num_steps // 3 < t < (num_steps // 3) + 15:
                drift = -0.0015
                sigma_step = 0.003
                trade_side = Side.SELL
                is_toxic = True

        elif scenario == "liquidity_shortage":
            if num_steps // 4 <= t < (num_steps // 4) + 60:
                bid_top_qty = float(rng.integers(1, 5))
                ask_top_qty = float(rng.integers(1, 5))
                spread_ticks = int(rng.integers(10, 22))
                sigma_step = 0.0025

        elif scenario == "informed_buyers":
            if num_steps // 4 <= t < (num_steps // 4) + 50:
                is_toxic = True
                drift = 0.0018
                sigma_step = 0.0022
                trade_side = Side.BUY if rng.random() < 0.90 else Side.SELL
                trade_qty = float(rng.integers(15, 35))
                bid_top_qty = float(rng.integers(80, 140))
                ask_top_qty = float(rng.integers(5, 15))
                spread_ticks = 3

        elif scenario == "informed_sellers":
            if num_steps // 4 <= t < (num_steps // 4) + 50:
                is_toxic = True
                drift = -0.0018
                sigma_step = 0.0022
                trade_side = Side.SELL if rng.random() < 0.90 else Side.BUY
                trade_qty = float(rng.integers(15, 35))
                bid_top_qty = float(rng.integers(5, 15))
                ask_top_qty = float(rng.integers(80, 140))
                spread_ticks = 3

        elif scenario == "market_shutdown":
            if num_steps // 2 <= t < (num_steps // 2) + 20:
                is_halted = True

        elif scenario == "mixed_realistic":
            # Realistic multi-regime benchmark tape
            if 180 <= t < 240:
                # Informed buying burst
                regime_label = "INFORMED_BUY"
                is_toxic = True
                drift = 0.0016
                sigma_step = 0.0020
                trade_side = Side.BUY if rng.random() < 0.88 else Side.SELL
                trade_qty = float(rng.integers(14, 30))
                bid_top_qty = float(rng.integers(70, 120))
                ask_top_qty = float(rng.integers(8, 18))
                spread_ticks = 3
            elif 420 <= t < 470:
                # High volatility & liquidity dip
                regime_label = "HIGH_VOL"
                is_toxic = True
                sigma_step = 0.0045
                spread_ticks = int(rng.integers(5, 10))
                bid_top_qty = float(rng.integers(6, 16))
                ask_top_qty = float(rng.integers(6, 16))
                trade_qty = float(rng.integers(10, 24))
            elif 650 <= t < 710:
                # Informed selling burst
                regime_label = "INFORMED_SELL"
                is_toxic = True
                drift = -0.0016
                sigma_step = 0.0020
                trade_side = Side.SELL if rng.random() < 0.88 else Side.BUY
                trade_qty = float(rng.integers(14, 30))
                bid_top_qty = float(rng.integers(8, 18))
                ask_top_qty = float(rng.integers(70, 120))
                spread_ticks = 3
            else:
                regime_label = "NORMAL"
                drift = 0.01 * (anchor_mid - mid) / anchor_mid

        if is_halted:
            snap = MarketSnapshot(
                sequence_id=seq,
                timestamp=ts,
                symbol=symbol,
                bids=(),
                asks=(),
                last_trade=None,
                is_halted=True,
                is_synthetic=True,
            )
            steps.append(GeneratedStep(snap, "HALTED", False))
            continue

        shock = float(rng.normal(0.0, sigma_step))
        mid = max(float(tick) * 10.0, mid * math.exp(drift + shock))

        half_sp = (spread_ticks * float(tick)) / 2.0
        best_bid_px = max(tick, round_to_tick(Decimal(f"{mid - half_sp:.6f}"), tick, mode="down"))
        best_ask_px = round_to_tick(Decimal(f"{mid + half_sp:.6f}"), tick, mode="up")
        if best_bid_px >= best_ask_px:
            best_ask_px = best_bid_px + tick

        bids: list[OrderBookLevel] = []
        asks: list[OrderBookLevel] = []
        for lvl in range(depth_levels):
            b_px = best_bid_px - (tick * Decimal(lvl))
            a_px = best_ask_px + (tick * Decimal(lvl))
            if b_px <= Decimal("0"):
                break
            b_q = Decimal(str(max(1, int(round(bid_top_qty * (1.0 + 0.25 * lvl))))))
            a_q = Decimal(str(max(1, int(round(ask_top_qty * (1.0 + 0.25 * lvl))))))
            bids.append(OrderBookLevel(price=b_px, quantity=b_q))
            asks.append(OrderBookLevel(price=a_px, quantity=a_q))

        trade_px = best_ask_px if trade_side == Side.BUY else best_bid_px
        trade = TradeEvent(
            sequence_id=seq,
            timestamp=ts,
            price=trade_px,
            quantity=Decimal(str(int(trade_qty))),
            side=trade_side,
            trade_id=f"TRD-{seed}-{seq:06d}",
        )
        snap = MarketSnapshot(
            sequence_id=seq,
            timestamp=ts,
            symbol=symbol,
            bids=tuple(bids),
            asks=tuple(asks),
            last_trade=trade,
            is_halted=False,
            is_synthetic=True,
        )
        steps.append(GeneratedStep(snap, regime_label, is_toxic))

    return steps


def save_market_csv(steps: list[GeneratedStep], path: str | Path) -> Path:
    """Persist generated synthetic market steps to CSV for reproducible runs."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for step in steps:
        s = step.snapshot
        best_bid = str(s.bids[0].price) if s.bids else ""
        best_ask = str(s.asks[0].price) if s.asks else ""
        bid_qty = str(s.bids[0].quantity) if s.bids else "0"
        ask_qty = str(s.asks[0].quantity) if s.asks else "0"
        rows.append(
            {
                "sequence_id": s.sequence_id,
                "timestamp": s.timestamp,
                "symbol": s.symbol,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "bid_qty": bid_qty,
                "ask_qty": ask_qty,
                "trade_price": str(s.last_trade.price) if s.last_trade else "",
                "trade_qty": str(s.last_trade.quantity) if s.last_trade else "0",
                "trade_side": s.last_trade.side.value if s.last_trade else Side.UNKNOWN.value,
                "trade_id": s.last_trade.trade_id if s.last_trade else "",
                "is_halted": s.is_halted,
                "regime_label": step.regime_label,
                "is_toxic_ground_truth": step.is_toxic_ground_truth,
                "is_synthetic": True,
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def load_market_csv(
    path: str | Path,
    tick_size: Decimal = Decimal("0.01"),
    depth_levels: int = 3,
) -> list[GeneratedStep]:
    """Load market snapshots from a CSV file into validated GeneratedStep records."""
    df = pd.read_csv(path)
    tick = to_decimal(tick_size, "tick_size")
    steps: list[GeneratedStep] = []

    for _, row in df.iterrows():
        seq = int(row["sequence_id"])
        ts = float(row["timestamp"])
        symbol = str(row["symbol"])
        is_halted = bool(row.get("is_halted", False))
        regime_label = str(row.get("regime_label", "CSV_DATA"))
        is_toxic = bool(row.get("is_toxic_ground_truth", False))

        if is_halted or pd.isna(row["best_bid"]) or pd.isna(row["best_ask"]):
            snap = MarketSnapshot(
                sequence_id=seq,
                timestamp=ts,
                symbol=symbol,
                bids=(),
                asks=(),
                last_trade=None,
                is_halted=True,
                is_synthetic=bool(row.get("is_synthetic", True)),
            )
            steps.append(GeneratedStep(snap, regime_label, is_toxic))
            continue

        b_px = to_decimal(str(row["best_bid"]), "best_bid")
        a_px = to_decimal(str(row["best_ask"]), "best_ask")
        b_qty = to_decimal(str(row["bid_qty"]), "bid_qty")
        a_qty = to_decimal(str(row["ask_qty"]), "ask_qty")

        bids = tuple(
            OrderBookLevel(b_px - tick * Decimal(i), b_qty * Decimal(i + 1))
            for i in range(depth_levels)
            if (b_px - tick * Decimal(i)) > Decimal("0")
        )
        asks = tuple(
            OrderBookLevel(a_px + tick * Decimal(i), a_qty * Decimal(i + 1))
            for i in range(depth_levels)
        )

        trade: Optional[TradeEvent] = None
        if not pd.isna(row.get("trade_price")) and str(row.get("trade_price")).strip() != "":
            trade = TradeEvent(
                sequence_id=seq,
                timestamp=ts,
                price=to_decimal(str(row["trade_price"]), "trade_price"),
                quantity=to_decimal(str(row["trade_qty"]), "trade_qty"),
                side=Side(str(row.get("trade_side", "UNKNOWN"))),
                trade_id=str(row.get("trade_id", f"CSV-TRD-{seq}")),
            )

        snap = MarketSnapshot(
            sequence_id=seq,
            timestamp=ts,
            symbol=symbol,
            bids=bids,
            asks=asks,
            last_trade=trade,
            is_halted=False,
            is_synthetic=bool(row.get("is_synthetic", True)),
        )
        steps.append(GeneratedStep(snap, regime_label, is_toxic))

    return steps
