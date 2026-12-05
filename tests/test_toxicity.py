"""Tests for ToxicityDetector classification, hysteresis, protective behavior, and FP/FN metrics."""

from decimal import Decimal
from pathlib import Path

from src.market.market_analyzer import MarketFeatures, MarketRegime
from src.market.market_data import Side
from src.risk.toxicity import ToxicityDetector, ToxicityLevel
from src.simulation.market_generator import generate_synthetic_market
from src.simulation.simulator import MarketSimulator
from src.strategy.market_maker import StrategyMode
from src.utils.validation import load_yaml_config


def _make_features(
    seq: int,
    obi: float = 0.0,
    tfi: float = 0.0,
    vol: float = 0.0008,
    vol_ratio: float = 1.0,
    intensity: float = 5.0,
    momentum: float = 0.0,
    side: Side = Side.BUY,
    mid: str = "100.00",
) -> MarketFeatures:
    return MarketFeatures(
        sequence_id=seq,
        timestamp=float(seq),
        mid_price=Decimal(mid),
        weighted_mid_price=Decimal(mid),
        spread=Decimal("0.02"),
        spread_bps=2.0,
        order_book_imbalance=obi,
        multi_level_imbalance=obi,
        trade_flow_imbalance=tfi,
        trade_intensity=intensity,
        short_term_momentum=momentum,
        rolling_volatility=vol,
        short_term_volatility=vol,
        volatility_ratio=vol_ratio,
        bid_depth=Decimal("50"),
        ask_depth=Decimal("50"),
        liquidity_score=1.0,
        last_trade_side=side,
        last_trade_qty=Decimal("10"),
        regime=MarketRegime.NORMAL,
    )


def test_toxicity_escalation_and_hysteresis_recovery() -> None:
    det = ToxicityDetector(recovery_cooldown_ticks=3, hysteresis_margin=5.0)

    # Calm ticks stay LOW
    for i in range(1, 5):
        a = det.assess(_make_features(seq=i))
        assert a.level == ToxicityLevel.LOW
        assert not a.protective_mode

    # Sustained toxic buying burst drives score into CRITICAL
    for i in range(5, 12):
        det.record_fill(i - 3, float(i - 3), Side.SELL, Decimal("100.00"), Decimal("5"))
        a = det.assess(
            _make_features(
                seq=i,
                obi=0.92,
                tfi=0.95,
                vol=0.006,
                vol_ratio=2.8,
                intensity=30.0,
                momentum=0.010,
                side=Side.BUY,
                mid="100.50",
            )
        )

    assert a.score >= 75.0
    assert a.level == ToxicityLevel.CRITICAL
    assert a.cancel_outstanding is True
    assert a.protective_mode is True
    assert a.toxic_direction == Side.BUY

    # Immediate calm tick must NOT immediately drop to LOW (hysteresis + cooldown)
    recovery_levels = []
    for i in range(12, 26):
        r = det.assess(_make_features(seq=i, mid="100.50"))
        recovery_levels.append(r.level)
    assert recovery_levels[0] != ToxicityLevel.LOW
    assert recovery_levels[-1] == ToxicityLevel.LOW


def test_toxicity_reacts_to_informed_selling_jumps_and_reversals() -> None:
    det = ToxicityDetector()
    # Informed selling / downward jump
    for i in range(1, 7):
        a = det.assess(
            _make_features(
                seq=i,
                obi=-0.88,
                tfi=-0.90,
                vol=0.005,
                vol_ratio=2.5,
                intensity=26.0,
                momentum=-0.009,
                side=Side.SELL,
            )
        )
    assert a.level in (ToxicityLevel.HIGH, ToxicityLevel.CRITICAL)
    assert a.toxic_direction == Side.SELL

    # Rapid reversal to informed buying
    for i in range(7, 13):
        b = det.assess(
            _make_features(
                seq=i,
                obi=0.90,
                tfi=0.92,
                vol=0.0055,
                vol_ratio=2.6,
                intensity=28.0,
                momentum=0.009,
                side=Side.BUY,
            )
        )
    assert b.level in (ToxicityLevel.HIGH, ToxicityLevel.CRITICAL)
    assert b.toxic_direction == Side.BUY


def test_toxicity_false_positive_and_false_negative_rates_on_labeled_tape() -> None:
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml_config(root / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(root / "config" / "risk_limits.yaml")

    steps = generate_synthetic_market(num_steps=1000, seed=42, scenario="mixed_realistic")
    res = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=42).run(
        steps, StrategyMode.ADVERSARIAL_AGENT, "tox_eval"
    )
    tp = res.toxicity_confusion["tp"]
    fp = res.toxicity_confusion["fp"]
    tn = res.toxicity_confusion["tn"]
    fn = res.toxicity_confusion["fn"]

    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    assert recall >= 0.90
    assert fpr <= 0.15
