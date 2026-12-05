"""Tests for market data models and strict MarketDataValidator."""

from decimal import Decimal
import pytest

from src.market.market_data import (
    InvalidMarketDataError,
    MarketDataValidator,
    MarketSnapshot,
    OrderBookLevel,
    Side,
    TradeEvent,
)


def _valid_snap(seq: int = 1, ts: float = 100.0, bid: str = "99.99", ask: str = "100.01") -> MarketSnapshot:
    return MarketSnapshot(
        sequence_id=seq,
        timestamp=ts,
        symbol="YUBI-BOND-SIM",
        bids=(OrderBookLevel(Decimal(bid), Decimal("10")),),
        asks=(OrderBookLevel(Decimal(ask), Decimal("10")),),
        last_trade=TradeEvent(seq, ts, Decimal("100.00"), Decimal("2"), Side.BUY, f"T-{seq}"),
    )


def test_rejects_non_positive_price_and_negative_qty() -> None:
    with pytest.raises(InvalidMarketDataError):
        OrderBookLevel(Decimal("0"), Decimal("5"))
    with pytest.raises(InvalidMarketDataError):
        OrderBookLevel(Decimal("-10"), Decimal("5"))
    with pytest.raises(InvalidMarketDataError):
        OrderBookLevel(Decimal("100"), Decimal("-1"))


def test_rejects_crossed_or_locked_order_book() -> None:
    validator = MarketDataValidator()
    crossed = _valid_snap(bid="100.05", ask="100.01")
    with pytest.raises(InvalidMarketDataError, match="Crossed"):
        validator.validate(crossed)

    locked = _valid_snap(bid="100.00", ask="100.00")
    with pytest.raises(InvalidMarketDataError, match="Crossed"):
        validator.validate(locked)


def test_rejects_zero_top_quantity_and_empty_sides() -> None:
    validator = MarketDataValidator()
    zero_qty = MarketSnapshot(
        sequence_id=1,
        timestamp=10.0,
        symbol="YUBI-BOND-SIM",
        bids=(OrderBookLevel(Decimal("99.99"), Decimal("0")),),
        asks=(OrderBookLevel(Decimal("100.01"), Decimal("10")),),
    )
    with pytest.raises(InvalidMarketDataError):
        validator.validate(zero_qty)

    empty_book = MarketSnapshot(
        sequence_id=2,
        timestamp=11.0,
        symbol="YUBI-BOND-SIM",
        bids=(),
        asks=(),
        is_halted=False,
    )
    with pytest.raises(InvalidMarketDataError, match="Empty"):
        validator.validate(empty_book)


def test_rejects_duplicate_out_of_order_and_stale_events() -> None:
    validator = MarketDataValidator(stale_threshold_seconds=2.0)
    snap1 = _valid_snap(seq=10, ts=100.0)
    validator.validate(snap1, current_wall_time=101.0)

    with pytest.raises(InvalidMarketDataError, match="Duplicate"):
        validator.validate(_valid_snap(seq=10, ts=100.5))

    with pytest.raises(InvalidMarketDataError, match="Out-of-order sequence"):
        validator.validate(_valid_snap(seq=9, ts=101.0))

    with pytest.raises(InvalidMarketDataError, match="Out-of-order timestamp"):
        validator.validate(_valid_snap(seq=11, ts=99.0))

    with pytest.raises(InvalidMarketDataError, match="Stale"):
        validator.validate(_valid_snap(seq=12, ts=101.0), current_wall_time=110.0)


def test_accepts_halted_snapshot_without_levels() -> None:
    validator = MarketDataValidator()
    halted = MarketSnapshot(
        sequence_id=1,
        timestamp=10.0,
        symbol="YUBI-BOND-SIM",
        bids=(),
        asks=(),
        is_halted=True,
    )
    assert validator.validate(halted).is_halted is True
