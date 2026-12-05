"""Tests for FairValueEngine, SpreadOptimizer, and AvellanedaStoikovPricer."""

from decimal import Decimal

from src.market.market_analyzer import MarketFeatures, MarketRegime
from src.market.market_data import Side
from src.strategy.fair_value import FairValueEngine
from src.strategy.pricing import AvellanedaStoikovPricer
from src.strategy.spread_optimizer import SpreadOptimizer


def _sample_features(
    mid: str = "100.00",
    wmid: str = "100.01",
    obi: float = 0.0,
    vol: float = 0.002,
) -> MarketFeatures:
    return MarketFeatures(
        sequence_id=10,
        timestamp=10.0,
        mid_price=Decimal(mid),
        weighted_mid_price=Decimal(wmid),
        spread=Decimal("0.04"),
        spread_bps=4.0,
        order_book_imbalance=obi,
        multi_level_imbalance=obi,
        trade_flow_imbalance=0.0,
        trade_intensity=5.0,
        short_term_momentum=0.0,
        rolling_volatility=vol,
        short_term_volatility=vol,
        volatility_ratio=1.0,
        bid_depth=Decimal("50"),
        ask_depth=Decimal("50"),
        liquidity_score=1.0,
        last_trade_side=Side.BUY,
        last_trade_qty=Decimal("5"),
        regime=MarketRegime.NORMAL,
    )


def test_fair_value_reacts_to_positive_imbalance() -> None:
    fv_eng = FairValueEngine()
    neutral = fv_eng.estimate(_sample_features(obi=0.0, wmid="100.00"))
    bullish = fv_eng.estimate(_sample_features(obi=0.8, wmid="100.02"))
    bearish = fv_eng.estimate(_sample_features(obi=-0.8, wmid="99.98"))
    assert bullish.fair_value > neutral.fair_value > bearish.fair_value


def test_avellaneda_stoikov_inventory_skew_and_spread_ordering() -> None:
    pricer = AvellanedaStoikovPricer(
        gamma=0.2,
        horizon_tau=1.0,
        tick_size=Decimal("0.01"),
        spread_optimizer=SpreadOptimizer(gamma=0.2, kappa=40.0, tick_size=Decimal("0.01")),
    )
    f = _sample_features(vol=0.003)
    flat_q = pricer.compute_quotes(Decimal("100.00"), Decimal("0"), f, Decimal("10"), Decimal("10"))
    long_q = pricer.compute_quotes(Decimal("100.00"), Decimal("20"), f, Decimal("10"), Decimal("10"))
    short_q = pricer.compute_quotes(Decimal("100.00"), Decimal("-20"), f, Decimal("10"), Decimal("10"))

    assert long_q.reservation_price < flat_q.reservation_price < short_q.reservation_price
    assert flat_q.bid_price is not None and flat_q.ask_price is not None
    assert flat_q.bid_price < flat_q.ask_price
    assert (flat_q.bid_price % Decimal("0.01")) == Decimal("0")
    assert (flat_q.ask_price % Decimal("0.01")) == Decimal("0")


def test_toxicity_multiplier_widens_spread() -> None:
    opt = SpreadOptimizer(gamma=0.15, kappa=50.0, tick_size=Decimal("0.01"))
    f = _sample_features()
    low_sp = opt.compute_spread(Decimal("100.00"), f, toxicity_spread_multiplier=1.0)
    high_sp = opt.compute_spread(Decimal("100.00"), f, toxicity_spread_multiplier=3.0)
    assert high_sp.final_spread > low_sp.final_spread
