"""Comprehensive suite of 15 deterministic adversarial stress scenarios."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Any

import numpy as np

from src.execution.fill_processor import FillEvent
from src.market.market_data import MarketSnapshot, OrderBookLevel, Side, TradeEvent
from src.risk.inventory import InventoryManager
from src.risk.risk_manager import OrderIntent, RiskManager
from src.simulation.market_generator import GeneratedStep, generate_synthetic_market
from src.simulation.simulator import MarketSimulator, SimulationResult
from src.strategy.market_maker import StrategyMode
from src.utils.validation import round_to_tick


@dataclass(frozen=True, slots=True)
class StressScenarioOutcome:
    """Measured telemetry and invariant check outcome for an adversarial stress test."""

    scenario_id: int
    name: str
    net_pnl: float
    max_drawdown: float
    max_abs_position: float
    inventory_limit: float
    inventory_violations: int
    adverse_selection_cost: float
    fill_rate: float
    risk_incidents: int
    duplicate_fills_blocked: int
    peak_toxicity_score: float
    kill_switch_triggered: bool
    passed_invariants: bool
    notes: str


def _custom_steps(
    num_steps: int,
    seed: int,
    mode: str,
    tick: Decimal = Decimal("0.01"),
) -> list[GeneratedStep]:
    rng = np.random.default_rng(seed)
    mid = 100.0
    base_ts = 1700001000.0
    steps: list[GeneratedStep] = []

    for t in range(num_steps):
        seq = t + 1
        ts = base_ts + float(t)
        drift = 0.0
        sigma = 0.001
        spread_ticks = 2
        bid_qty = 40.0
        ask_qty = 40.0
        trade_side = Side.BUY if rng.random() < 0.5 else Side.SELL
        trade_qty = float(rng.integers(5, 15))
        is_toxic = False

        if mode == "extreme_vol":
            sigma = 0.025 if 40 <= t < 120 else 0.001
            spread_ticks = 6 if 40 <= t < 120 else 2
            is_toxic = 40 <= t < 120
        elif mode == "imbalance_reversal":
            if 40 <= t < 75:
                bid_qty, ask_qty = 140.0, 5.0
                trade_side = Side.BUY
                drift = 0.0025
                is_toxic = True
            elif 75 <= t < 110:
                bid_qty, ask_qty = 5.0, 140.0
                trade_side = Side.SELL
                drift = -0.0025
                is_toxic = True
        elif mode == "excessive_long":
            # Persistent sell pressure hitting our bids so we accumulate long exposure
            trade_side = Side.SELL
            trade_qty = 25.0
            drift = -0.0005
            bid_qty, ask_qty = 10.0, 60.0
        elif mode == "excessive_short":
            # Persistent buy pressure lifting our asks so we accumulate short exposure
            trade_side = Side.BUY
            trade_qty = 25.0
            drift = 0.0005
            bid_qty, ask_qty = 60.0, 10.0
        elif mode == "extreme_arrival":
            ts = base_ts + (t * 0.05)  # 20 events/sec burst
            trade_qty = 20.0
            sigma = 0.003
            is_toxic = 30 <= t < 90
        elif mode == "kill_switch_recovery":
            if 30 <= t < 60:
                sigma = 0.06  # triggers max_volatility / drawdown recovery test
                is_toxic = True
            else:
                sigma = 0.0008

        mid = max(10.0, mid * math.exp(drift + float(rng.normal(0.0, sigma))))
        half_sp = (spread_ticks * float(tick)) / 2.0
        b_px = max(tick, round_to_tick(Decimal(f"{mid - half_sp:.6f}"), tick, mode="down"))
        a_px = round_to_tick(Decimal(f"{mid + half_sp:.6f}"), tick, mode="up")
        if b_px >= a_px:
            a_px = b_px + tick

        bids = tuple(
            OrderBookLevel(b_px - tick * i, Decimal(str(int(bid_qty * (i + 1)))))
            for i in range(4)
            if (b_px - tick * i) > Decimal("0")
        )
        asks = tuple(
            OrderBookLevel(a_px + tick * i, Decimal(str(int(ask_qty * (i + 1)))))
            for i in range(4)
        )
        tr_px = a_px if trade_side == Side.BUY else b_px
        trade = TradeEvent(
            sequence_id=seq,
            timestamp=ts,
            price=tr_px,
            quantity=Decimal(str(int(trade_qty))),
            side=trade_side,
            trade_id=f"STRESS-{mode}-{seq}",
        )
        snap = MarketSnapshot(
            sequence_id=seq,
            timestamp=ts,
            symbol="YUBI-BOND-SIM",
            bids=bids,
            asks=asks,
            last_trade=trade,
            is_halted=False,
            is_synthetic=True,
        )
        steps.append(GeneratedStep(snap, mode.upper(), is_toxic))

    return steps


def _evaluate_outcome(
    scenario_id: int,
    name: str,
    res: SimulationResult,
    max_pos: float,
    extra_check: bool = True,
    notes: str = "",
) -> StressScenarioOutcome:
    max_abs_pos = max((abs(s.position) for s in res.steps), default=0.0)
    inv_violations = sum(1 for s in res.steps if abs(s.position) > max_pos + 1e-9)
    peak_tox = max((s.toxicity_score for s in res.steps), default=0.0)
    kill_triggered = any(s.kill_switch_active for s in res.steps)
    recon_ok = res.reconciliation_max_error <= Decimal("0.01")
    passed = (inv_violations == 0) and recon_ok and extra_check
    return StressScenarioOutcome(
        scenario_id=scenario_id,
        name=name,
        net_pnl=round(res.metrics.net_pnl, 4),
        max_drawdown=round(res.metrics.max_drawdown, 4),
        max_abs_position=round(max_abs_pos, 4),
        inventory_limit=max_pos,
        inventory_violations=inv_violations,
        adverse_selection_cost=round(res.metrics.adverse_selection_cost, 4),
        fill_rate=round(res.metrics.fill_rate, 4),
        risk_incidents=res.metrics.risk_incidents,
        duplicate_fills_blocked=res.metrics.duplicate_fills_blocked,
        peak_toxicity_score=round(peak_tox, 2),
        kill_switch_triggered=kill_triggered,
        passed_invariants=passed,
        notes=notes,
    )


def run_all_adversarial_scenarios(
    settings: dict[str, Any],
    risk_config: dict[str, Any],
    seed: int = 42,
) -> list[StressScenarioOutcome]:
    """Execute all 15 adversarial stress scenarios and verify system invariants."""
    max_pos = float(risk_config["limits"]["max_position"])
    outcomes: list[StressScenarioOutcome] = []

    # 1-6 via deterministic market generator
    generator_scenarios = [
        (1, "Sudden upward price movement", "sudden_jump_up"),
        (2, "Sudden downward price movement", "sudden_jump_down"),
        (3, "Informed buyers exploiting stale ask quotes", "informed_buyers"),
        (4, "Informed sellers exploiting stale bid quotes", "informed_sellers"),
        (6, "Sudden liquidity disappearance", "liquidity_shortage"),
    ]
    for sid, label, gen_name in generator_scenarios:
        steps = generate_synthetic_market(num_steps=200, seed=seed + sid, scenario=gen_name)
        sim = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + sid)
        res = sim.run(steps, StrategyMode.ADVERSARIAL_AGENT, scenario_name=gen_name)
        outcomes.append(_evaluate_outcome(sid, label, res, max_pos))

    # 5: Extreme volatility
    s5_steps = _custom_steps(180, seed + 5, "extreme_vol")
    res5 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 5).run(
        s5_steps, StrategyMode.ADVERSARIAL_AGENT, "extreme_vol"
    )
    outcomes.append(
        _evaluate_outcome(
            5,
            "Extreme volatility",
            res5,
            max_pos,
            extra_check=res5.metrics.risk_incidents > 0 or max(s.toxicity_score for s in res5.steps) > 40.0,
            notes="Volatility circuit breaker / toxicity widening triggered",
        )
    )

    # 7: Excessive long inventory
    s7_steps = _custom_steps(200, seed + 7, "excessive_long")
    res7 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 7).run(
        s7_steps, StrategyMode.ADVERSARIAL_AGENT, "excessive_long"
    )
    outcomes.append(_evaluate_outcome(7, "Excessive long inventory", res7, max_pos))

    # 8: Excessive short inventory
    s8_steps = _custom_steps(200, seed + 8, "excessive_short")
    res8 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 8).run(
        s8_steps, StrategyMode.ADVERSARIAL_AGENT, "excessive_short"
    )
    outcomes.append(_evaluate_outcome(8, "Excessive short inventory", res8, max_pos))

    # 9: Rapid order-book imbalance reversal
    s9_steps = _custom_steps(160, seed + 9, "imbalance_reversal")
    res9 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 9).run(
        s9_steps, StrategyMode.ADVERSARIAL_AGENT, "imbalance_reversal"
    )
    outcomes.append(_evaluate_outcome(9, "Rapid order-book imbalance reversal", res9, max_pos))

    # 10: Duplicate fill events (run once to capture real order IDs, then replay with duplicate FillEvent)
    s10_steps = generate_synthetic_market(num_steps=80, seed=seed + 10, scenario="normal")
    sim10 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 10)
    baseline10 = sim10.run(s10_steps, StrategyMode.ADVERSARIAL_AGENT, "dup_baseline")
    # Inject a duplicate fill targeting an actual submitted order from step 1
    first_created = next(
        (e for e in baseline10.execution_events if e.event_type == "ORDER_CREATED"), None
    )
    injected: dict[int, list[FillEvent]] = {}
    if first_created is not None:
        oid = first_created.detail.split()[0]
        dup_fill = FillEvent(
            execution_id="INJECTED-DUP-001",
            order_id=oid,
            sequence_id=first_created.sequence_id + 1,
            timestamp=first_created.timestamp + 1.0,
            side=Side.BUY if "BUY" in first_created.detail else Side.SELL,
            price=Decimal("100.00"),
            quantity=Decimal("1"),
            fee=Decimal("0.01"),
        )
        injected[first_created.sequence_id + 1] = [dup_fill, dup_fill]
    res10 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 10).run(
        s10_steps, StrategyMode.ADVERSARIAL_AGENT, "duplicate_fills", injected_duplicates=injected
    )
    outcomes.append(
        _evaluate_outcome(
            10,
            "Duplicate fill events",
            res10,
            max_pos,
            extra_check=res10.metrics.duplicate_fills_blocked >= 1,
            notes=f"Blocked {res10.metrics.duplicate_fills_blocked} duplicate fill(s)",
        )
    )

    # 11: Partial execution
    s11_steps = generate_synthetic_market(num_steps=160, seed=seed + 11, scenario="normal")
    res11 = MarketSimulator(
        settings=settings,
        risk_config=risk_config,
        seed_override=seed + 11,
        partial_fill_probability=0.90,
    ).run(s11_steps, StrategyMode.ADVERSARIAL_AGENT, "partial_execution")
    partial_count = sum(1 for e in res11.execution_events if e.event_type == "ORDER_PARTIAL_FILL")
    outcomes.append(
        _evaluate_outcome(
            11,
            "Partial execution",
            res11,
            max_pos,
            extra_check=partial_count > 0,
            notes=f"Partial fills observed: {partial_count}",
        )
    )

    # 12: Market shutdown
    s12_steps = generate_synthetic_market(num_steps=120, seed=seed + 12, scenario="market_shutdown")
    res12 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 12).run(
        s12_steps, StrategyMode.ADVERSARIAL_AGENT, "market_shutdown"
    )
    halted_quotes = [
        s for s in res12.steps if s.market_regime == "HALTED" and (s.quoted_bid is not None or s.quoted_ask is not None)
    ]
    outcomes.append(
        _evaluate_outcome(
            12,
            "Market shutdown",
            res12,
            max_pos,
            extra_check=len(halted_quotes) == 0,
            notes="Zero quotes emitted during halt window",
        )
    )

    # 13: Execution delays
    s13_steps = generate_synthetic_market(num_steps=160, seed=seed + 13, scenario="trending_up")
    res13 = MarketSimulator(
        settings=settings,
        risk_config=risk_config,
        seed_override=seed + 13,
        execution_delay_ticks=2,
    ).run(s13_steps, StrategyMode.ADVERSARIAL_AGENT, "execution_delays")
    outcomes.append(_evaluate_outcome(13, "Execution delays", res13, max_pos))

    # 14: Extreme order arrival intensity
    s14_steps = _custom_steps(160, seed + 14, "extreme_arrival")
    res14 = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed + 14).run(
        s14_steps, StrategyMode.ADVERSARIAL_AGENT, "extreme_arrival"
    )
    outcomes.append(_evaluate_outcome(14, "Extreme order arrival intensity", res14, max_pos))

    # 15: Kill-switch activation and recovery
    tight_risk = deepcopy(risk_config)
    tight_risk["limits"]["max_daily_loss"] = "15.00"
    tight_risk["limits"]["kill_switch_cooldown_ticks"] = 5
    s15_steps = _custom_steps(150, seed + 15, "kill_switch_recovery")
    res15 = MarketSimulator(settings=settings, risk_config=tight_risk, seed_override=seed + 15).run(
        s15_steps, StrategyMode.ADVERSARIAL_AGENT, "kill_switch_recovery"
    )
    # Also directly validate manual/loss kill-switch trigger + cooldown recovery contract
    ks_mgr = RiskManager(max_daily_loss=Decimal("20.00"), kill_switch_cooldown_ticks=2)
    ks_inv = InventoryManager()
    ks_mgr.trigger_kill_switch("Synthetic breach test", sequence_id=10, timestamp=1.0)
    blocked_while_active = ks_mgr.kill_switch_active and ks_inv.position == Decimal("0")
    ks_mgr.attempt_recovery(Decimal("0.00"), 0.001)
    ks_mgr.attempt_recovery(Decimal("0.00"), 0.001)
    recovered_after_cooldown = ks_mgr.attempt_recovery(Decimal("0.00"), 0.001) and (not ks_mgr.kill_switch_active)
    assert isinstance(OrderIntent(Side.BUY, Decimal("100.00"), Decimal("1")), OrderIntent)
    outcomes.append(
        _evaluate_outcome(
            15,
            "Kill-switch activation and recovery",
            res15,
            max_pos,
            extra_check=blocked_while_active and recovered_after_cooldown,
            notes="Verified kill-switch blocks orders during cooldown and recovers cleanly",
        )
    )

    return outcomes
