"""Tests for OrderBook microstructure calculations and VolatilityEstimator."""

from decimal import Decimal
import math
import pytest

from src.market.market_analyzer import MarketAnalyzer, MarketRegime
from src.market.market_data import InvalidMarketDataError, MarketSnapshot, OrderBookLevel, Side, TradeEvent
from src.market.order_book import OrderBook
from src.market.volatility import VolatilityEstimator


def test_order_book_exact_formulas() -> None:
    book = OrderBook(symbol="YUBI-BOND-SIM")
    snap = MarketSnapshot(
        sequence_id=1,
        timestamp=1.0,
        symbol="YUBI-BOND-SIM",
        bids=(
            OrderBookLevel(Decimal("100.00"), Decimal("30")),
            OrderBookLevel(Decimal("99.98"), Decimal("60")),
        ),
        asks=(
            OrderBookLevel(Decimal("100.10"), Decimal("10")),
            OrderBookLevel(Decimal("100.12"), Decimal("20")),
        ),
    )
    book.update(snap)
    assert book.mid_price() == Decimal("100.05")
    assert book.spread() == Decimal("0.10")
    assert book.order_book_imbalance() == pytest.approx((30 - 10) / 40, rel=1e-9)
    expected_wm = (Decimal("100.10") * Decimal("30") + Decimal("100.00") * Decimal("10")) / Decimal("40")
    assert book.weighted_mid_price() == expected_wm
    assert book.multi_level_imbalance() > 0.0


def test_order_book_empty_raises() -> None:
    book = OrderBook(symbol="YUBI-BOND-SIM")
    assert not book.has_valid_book
    with pytest.raises(InvalidMarketDataError):
        book.mid_price()


def test_volatility_log_return_formula() -> None:
    est = VolatilityEstimator(window=10)
    prices = [100.0, 101.0, 102.01, 100.9899]
    for p in prices:
        est.update(p)
    rets = [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
    mean = sum(rets) / len(rets)
    expected_std = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
    assert est.rolling_volatility() == pytest.approx(expected_std, rel=1e-9)


def test_market_analyzer_handles_halted_regime() -> None:
    book = OrderBook(symbol="YUBI-BOND-SIM")
    analyzer = MarketAnalyzer()
    book.update(
        MarketSnapshot(
            sequence_id=1,
            timestamp=1.0,
            symbol="YUBI-BOND-SIM",
            bids=(OrderBookLevel(Decimal("99.99"), Decimal("10")),),
            asks=(OrderBookLevel(Decimal("100.01"), Decimal("10")),),
            last_trade=TradeEvent(1, 1.0, Decimal("100.01"), Decimal("5"), Side.BUY, "T1"),
        )
    )
    f1 = analyzer.analyze(book)
    assert f1.regime != MarketRegime.HALTED

    book.update(
        MarketSnapshot(
            sequence_id=2,
            timestamp=2.0,
            symbol="YUBI-BOND-SIM",
            bids=(),
            asks=(),
            is_halted=True,
        )
    )
    f2 = analyzer.analyze(book)
    assert f2.regime == MarketRegime.HALTED
