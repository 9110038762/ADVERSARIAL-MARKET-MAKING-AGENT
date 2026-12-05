"""Property-based (Hypothesis) and system-level invariant verification tests."""

from decimal import Decimal
from pathlib import Path

from hypothesis import given, settings as hyp_settings, strategies as st

from src.market.market_analyzer import MarketFeatures, MarketRegime
from src.market.market_data import MarketSnapshot, OrderBookLevel, Side
from src.risk.inventory import InventoryManager
from src.risk.risk_manager import OrderIntent, RiskManager
from src.risk.toxicity import ToxicityLevel
from src.simulation.market_generator import generate_synthetic_market
from src.simulation.simulator import MarketSimulator
from src.strategy.market_maker import StrategyMode
from src.strategy.pricing import AvellanedaStoikovPricer
from src.strategy.spread_optimizer import SpreadOptimizer
from src.utils.validation import load_yaml_config


# Invariant 1 & 11: Bid < Ask and tick alignment across arbitrary inventory, fair value, and volatility
@hyp_settings(max_examples=60)
@given(
    fair_px=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    inventory=st.integers(min_value=-100, max_value=100),
    vol=st.floats(min_value=0.0001, max_value=0.05, allow_nan=False, allow_infinity=False),
    tox_mult=st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_invariant_bid_strictly_below_ask_and_tick_aligned(
    fair_px: float,
    inventory: int,
    vol: float,
    tox_mult: float,
) -> None:
    tick = Decimal("0.01")
    pricer = AvellanedaStoikovPricer(
        gamma=0.15,
        tick_size=tick,
        spread_optimizer=SpreadOptimizer(gamma=0.15, kappa=50.0, tick_size=tick),
    )
    fv = Decimal(f"{fair_px:.4f}")
    features = MarketFeatures(
        sequence_id=1,
        timestamp=1.0,
        mid_price=fv,
        weighted_mid_price=fv,
        spread=Decimal("0.02"),
        spread_bps=2.0,
        order_book_imbalance=0.0,
        multi_level_imbalance=0.0,
        trade_flow_imbalance=0.0,
        trade_intensity=5.0,
        short_term_momentum=0.0,
        rolling_volatility=vol,
        short_term_volatility=vol,
        volatility_ratio=1.0,
        bid_depth=Decimal("50"),
        ask_depth=Decimal("50"),
        liquidity_score=1.0,
        last_trade_side=Side.UNKNOWN,
        last_trade_qty=Decimal("1"),
        regime=MarketRegime.NORMAL,
    )
    q = pricer.compute_quotes(
        fair_price=fv,
        inventory=Decimal(inventory),
        features=features,
        bid_qty=Decimal("5"),
        ask_qty=Decimal("5"),
        toxicity_spread_multiplier=tox_mult,
    )
    assert q.bid_price is not None and q.ask_price is not None
    assert q.bid_price < q.ask_price
    assert (q.bid_price % tick) == Decimal("0")
    assert (q.ask_price % tick) == Decimal("0")


# Invariant 5 & 7: Risk violations reject unsafe orders and kill switch blocks all new orders
def test_invariant_risk_rejections_and_kill_switch() -> None:
    rm = RiskManager(
        max_position=Decimal("10"),
        max_order_qty=Decimal("5"),
        max_daily_loss=Decimal("50.00"),
    )
    inv = InventoryManager(max_position=Decimal("10"))
    inv.apply_fill(Side.BUY, Decimal("8"), Decimal("100.00"))

    features = MarketFeatures(
        sequence_id=1,
        timestamp=1.0,
        mid_price=Decimal("100.00"),
        weighted_mid_price=Decimal("100.00"),
        spread=Decimal("0.02"),
        spread_bps=2.0,
        order_book_imbalance=0.0,
        multi_level_imbalance=0.0,
        trade_flow_imbalance=0.0,
        trade_intensity=1.0,
        short_term_momentum=0.0,
        rolling_volatility=0.001,
        short_term_volatility=0.001,
        volatility_ratio=1.0,
        bid_depth=Decimal("50"),
        ask_depth=Decimal("50"),
        liquidity_score=1.0,
        last_trade_side=Side.UNKNOWN,
        last_trade_qty=Decimal("1"),
        regime=MarketRegime.NORMAL,
    )

    # Order exceeding remaining position capacity (8 + 4 = 12 > 10) and qty > max_order_qty (6 > 5)
    decision = rm.evaluate_quotes(
        intents=[
            OrderIntent(Side.BUY, Decimal("99.99"), Decimal("4")),
            OrderIntent(Side.SELL, Decimal("100.01"), Decimal("6")),
        ],
        inventory=inv,
        features=features,
    )
    assert len(decision.approved_orders) == 0
    assert len(decision.rejected_orders) == 2

    # Kill switch blocks even safe orders
    rm.trigger_kill_switch("Manual emergency test", 2, 2.0)
    decision_ks = rm.evaluate_quotes(
        intents=[OrderIntent(Side.SELL, Decimal("100.01"), Decimal("2"))],
        inventory=inv,
        features=features,
    )
    assert decision_ks.kill_switch_active is True
    assert len(decision_ks.approved_orders) == 0
    assert decision_ks.cancel_all_open is True


# Invariant 4: Invalid market data cannot produce unsafe quotes
def test_invariant_invalid_market_data_cannot_produce_quotes() -> None:
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml_config(root / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(root / "config" / "risk_limits.yaml")

    steps = generate_synthetic_market(num_steps=10, seed=7, scenario="normal")
    # Replace step 5 with a crossed invalid book
    bad_snap = MarketSnapshot(
        sequence_id=5,
        timestamp=steps[4].snapshot.timestamp,
        symbol="YUBI-BOND-SIM",
        bids=(OrderBookLevel(Decimal("105.00"), Decimal("10")),),
        asks=(OrderBookLevel(Decimal("95.00"), Decimal("10")),),
        is_halted=False,
    )
    steps[4] = type(steps[4])(bad_snap, "INVALID_CROSSED", False)

    sim = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=7)
    res = sim.run(steps, StrategyMode.ADVERSARIAL_AGENT, "invalid_feed_test")
    # Step 5 must be skipped safely without crashing or emitting quotes
    assert all(s.sequence_id != 5 for s in res.steps)
    assert any(e.event_type == "ORDER_CANCELLED" for e in res.execution_events)


# Invariant 9 & 10: Identical inputs/seeds produce identical outputs AND zero look-ahead bias (prefix invariance)
def test_invariant_determinism_and_zero_lookahead_bias() -> None:
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml_config(root / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(root / "config" / "risk_limits.yaml")

    full_steps = generate_synthetic_market(num_steps=120, seed=99, scenario="mixed_realistic")
    run_a = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=99).run(
        full_steps, StrategyMode.ADVERSARIAL_AGENT, "det_a"
    )
    run_b = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=99).run(
        full_steps, StrategyMode.ADVERSARIAL_AGENT, "det_b"
    )
    assert run_a.steps == run_b.steps
    assert run_a.metrics.net_pnl == run_b.metrics.net_pnl

    # Truncate future beyond t=60 and verify steps 1..60 are bit-for-bit identical
    prefix_steps = full_steps[:60]
    run_prefix = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=99).run(
        prefix_steps, StrategyMode.ADVERSARIAL_AGENT, "prefix_60"
    )
    assert run_prefix.steps == run_a.steps[:60]


# Invariant 2, 6, 8, 11, 12 end-to-end check on mixed realistic tape
def test_invariant_end_to_end_system_properties() -> None:
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml_config(root / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(root / "config" / "risk_limits.yaml")
    max_pos = float(risk_cfg["limits"]["max_position"])

    steps = generate_synthetic_market(num_steps=250, seed=42, scenario="mixed_realistic")
    res = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=42).run(
        steps, StrategyMode.ADVERSARIAL_AGENT, "e2e_inv"
    )

    assert res.reconciliation_max_error <= Decimal("0.0001")
    for s in res.steps:
        assert abs(s.position) <= max_pos + 1e-9
        if s.quoted_bid is not None and s.quoted_ask is not None:
            assert s.quoted_bid < s.quoted_ask
        if s.toxicity_level == ToxicityLevel.CRITICAL.value:
            # In critical protective mode, cannot simultaneously expand both sides
            assert not (s.quoted_bid is not None and s.quoted_ask is not None)
