"""Deterministic event-driven market simulator and strategy runner."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import time
from typing import Any, Optional

from src.analytics.metrics import PerformanceMetrics, compute_metrics
from src.analytics.pnl import PnLLedger, PnLSnapshot
from src.execution.adapters import LocalSimulatorAdapter
from src.execution.execution_engine import ExecutionEngine, ExecutionEvent
from src.execution.fill_processor import FillEvent, FillProcessor
from src.execution.order_manager import OrderManager
from src.market.market_analyzer import MarketAnalyzer, MarketFeatures
from src.market.market_data import InvalidMarketDataError, MarketDataValidator
from src.market.order_book import OrderBook
from src.risk.inventory import InventoryManager
from src.risk.risk_manager import RiskManager
from src.risk.toxicity import AdverseSelectionEvent, ToxicityDetector, ToxicityLevel
from src.simulation.market_generator import GeneratedStep
from src.strategy.fair_value import FairValueEngine
from src.strategy.market_maker import MarketMakerStrategy, StrategyMode
from src.strategy.pricing import AvellanedaStoikovPricer
from src.strategy.spread_optimizer import SpreadOptimizer
from src.utils.validation import to_decimal


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Complete deterministic telemetry recorded at a single market event step."""

    sequence_id: int
    timestamp: float
    regime_label: str
    market_regime: str
    is_toxic_ground_truth: bool
    mid_price: float
    best_bid: float
    best_ask: float
    market_spread: float
    fair_value: float
    reservation_price: float
    quoted_bid: Optional[float]
    quoted_ask: Optional[float]
    quoted_bid_qty: float
    quoted_ask_qty: float
    dynamic_spread: float
    order_book_imbalance: float
    trade_flow_imbalance: float
    rolling_volatility: float
    toxicity_score: float
    toxicity_level: str
    toxicity_components: dict[str, float]
    position: float
    gross_exposure: float
    net_exposure: float
    utilization: float
    realized_pnl: float
    unrealized_pnl: float
    net_pnl: float
    drawdown: float
    kill_switch_active: bool
    strategy_explanation: str
    recommended_action: str


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Full output of a deterministic backtest / simulation run."""

    strategy_mode: StrategyMode
    scenario_name: str
    seed: int
    steps: list[StepRecord]
    pnl_history: list[PnLSnapshot]
    execution_events: list[ExecutionEvent]
    metrics: PerformanceMetrics
    reconciliation_max_error: Decimal
    toxicity_confusion: dict[str, int]
    adverse_selection_events: list[AdverseSelectionEvent]
    total_runtime_seconds: float
    strategy_latencies_ns: list[int]
    risk_latencies_ns: list[int]


@dataclass(slots=True)
class MarketSimulator:
    """Orchestrates deterministic simulation across Market, Strategy, Risk, and Execution."""

    settings: dict[str, Any]
    risk_config: dict[str, Any]
    seed_override: Optional[int] = None
    execution_delay_ticks: int = 0
    partial_fill_probability: float = 0.30

    def run(
        self,
        market_steps: list[GeneratedStep],
        strategy_mode: StrategyMode = StrategyMode.ADVERSARIAL_AGENT,
        scenario_name: str = "custom",
        injected_duplicates: Optional[dict[int, list[FillEvent]]] = None,
    ) -> SimulationResult:
        """Execute a complete deterministic simulation over `market_steps`."""
        t_start = time.perf_counter()
        inst = self.settings["instrument"]
        md_cfg = self.settings["market_data"]
        fv_cfg = self.settings["fair_value"]
        pr_cfg = self.settings["pricing"]
        tox_cfg = self.settings["toxicity"]
        sim_cfg = self.settings["simulation"]
        lim_cfg = self.risk_config["limits"]

        symbol = str(inst["symbol"])
        tick_size = to_decimal(inst["tick_size"], "tick_size")
        lot_size = to_decimal(inst["lot_size"], "lot_size")
        min_order_qty = to_decimal(inst["min_order_qty"], "min_order_qty")
        multiplier = to_decimal(inst["contract_multiplier"], "contract_multiplier")
        seed = self.seed_override if self.seed_override is not None else int(sim_cfg["random_seed"])

        validator = MarketDataValidator(
            min_price=to_decimal(md_cfg["min_price"], "min_price"),
            max_price=to_decimal(md_cfg["max_price"], "max_price"),
            stale_threshold_seconds=float(md_cfg["stale_threshold_seconds"]),
        )
        book = OrderBook(symbol=symbol, max_depth=int(md_cfg["max_book_depth"]), validator=validator)
        analyzer = MarketAnalyzer(
            volatility_window=int(md_cfg["volatility_window"]),
            momentum_window=int(md_cfg["momentum_window"]),
            trade_flow_window=int(md_cfg["trade_flow_window"]),
        )

        fv_engine = FairValueEngine(
            imbalance_alpha=float(fv_cfg["imbalance_alpha"]),
            weighted_mid_weight=float(fv_cfg["weighted_mid_weight"]),
            momentum_weight=float(fv_cfg["momentum_weight"]),
            trade_flow_weight=float(fv_cfg["trade_flow_weight"]),
            liquidity_damping=float(fv_cfg["liquidity_damping"]),
            tick_size=tick_size,
            min_price=to_decimal(md_cfg["min_price"], "min_price"),
        )
        spread_opt = SpreadOptimizer(
            gamma=float(pr_cfg["gamma"]),
            kappa=float(pr_cfg["kappa"]),
            horizon_tau=float(pr_cfg["horizon_tau"]),
            min_spread_ticks=int(pr_cfg["min_spread_ticks"]),
            max_spread_ticks=int(pr_cfg["max_spread_ticks"]),
            transaction_cost_bps=float(pr_cfg["transaction_cost_bps"]),
            volatility_spread_mult=float(pr_cfg["volatility_spread_mult"]),
            liquidity_spread_mult=float(pr_cfg["liquidity_spread_mult"]),
            tick_size=tick_size,
        )
        pricer = AvellanedaStoikovPricer(
            gamma=float(pr_cfg["gamma"]),
            horizon_tau=float(pr_cfg["horizon_tau"]),
            tick_size=tick_size,
            min_price=to_decimal(md_cfg["min_price"], "min_price"),
            spread_optimizer=spread_opt,
        )
        tox_detector = ToxicityDetector(
            weights=dict(tox_cfg["weights"]),
            moderate_threshold=float(tox_cfg["thresholds"]["moderate"]),
            high_threshold=float(tox_cfg["thresholds"]["high"]),
            critical_threshold=float(tox_cfg["thresholds"]["critical"]),
            hysteresis_margin=float(tox_cfg["hysteresis_margin"]),
            recovery_cooldown_ticks=int(tox_cfg["recovery_cooldown_ticks"]),
            spread_multipliers={
                ToxicityLevel.LOW: float(tox_cfg["spread_multipliers"]["low"]),
                ToxicityLevel.MODERATE: float(tox_cfg["spread_multipliers"]["moderate"]),
                ToxicityLevel.HIGH: float(tox_cfg["spread_multipliers"]["high"]),
                ToxicityLevel.CRITICAL: float(tox_cfg["spread_multipliers"]["critical"]),
            },
            size_multipliers={
                ToxicityLevel.LOW: float(tox_cfg["size_multipliers"]["low"]),
                ToxicityLevel.MODERATE: float(tox_cfg["size_multipliers"]["moderate"]),
                ToxicityLevel.HIGH: float(tox_cfg["size_multipliers"]["high"]),
                ToxicityLevel.CRITICAL: float(tox_cfg["size_multipliers"]["critical"]),
            },
        )
        strategy = MarketMakerStrategy(
            mode=strategy_mode,
            base_quote_size=to_decimal(pr_cfg["base_quote_size"], "base_quote_size"),
            lot_size=lot_size,
            tick_size=tick_size,
            fair_value_engine=fv_engine,
            pricer=pricer,
            toxicity_detector=tox_detector,
        )

        inventory = InventoryManager(
            max_position=to_decimal(lim_cfg["max_position"], "max_position"),
            max_gross_exposure=to_decimal(lim_cfg["max_gross_exposure"], "max_gross_exposure"),
            max_notional_exposure=to_decimal(lim_cfg["max_notional_exposure"], "max_notional_exposure"),
            contract_multiplier=multiplier,
        )
        risk_mgr = RiskManager(
            max_position=to_decimal(lim_cfg["max_position"], "max_position"),
            max_order_qty=to_decimal(lim_cfg["max_order_qty"], "max_order_qty"),
            max_gross_exposure=to_decimal(lim_cfg["max_gross_exposure"], "max_gross_exposure"),
            max_notional_exposure=to_decimal(lim_cfg["max_notional_exposure"], "max_notional_exposure"),
            max_position_utilization=float(lim_cfg["max_position_utilization"]),
            max_daily_loss=to_decimal(lim_cfg["max_daily_loss"], "max_daily_loss"),
            max_drawdown=to_decimal(lim_cfg["max_drawdown"], "max_drawdown"),
            max_volatility=float(lim_cfg["max_volatility"]),
            max_spread_bps=float(lim_cfg["max_spread_bps"]),
            max_open_orders=int(lim_cfg["max_open_orders"]),
            max_order_count_per_window=int(lim_cfg["max_order_count_per_window"]),
            kill_switch_cooldown_ticks=int(lim_cfg["kill_switch_cooldown_ticks"]),
        )
        order_mgr = OrderManager(
            symbol=symbol,
            tick_size=tick_size,
            lot_size=lot_size,
            min_order_qty=min_order_qty,
        )
        adapter = LocalSimulatorAdapter(
            random_seed=seed,
            tick_size=tick_size,
            lot_size=lot_size,
            maker_fee_bps=float(sim_cfg["maker_fee_bps"]),
            slippage_bps=float(sim_cfg["slippage_bps"]),
            base_fill_probability=float(sim_cfg["base_fill_probability"]),
            partial_fill_probability=self.partial_fill_probability,
            execution_delay_ticks=self.execution_delay_ticks,
        )
        exec_engine = ExecutionEngine(
            order_manager=order_mgr,
            adapter=adapter,
            fill_processor=FillProcessor(),
        )
        pnl_ledger = PnLLedger(contract_multiplier=multiplier)

        step_records: list[StepRecord] = []
        strategy_latencies: list[int] = []
        risk_latencies: list[int] = []
        total_latencies: list[int] = []
        max_recon_error = Decimal("0")
        last_valid_mid = to_decimal(sim_cfg["initial_mid_price"], "initial_mid_price")
        confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

        for item in market_steps:
            snap = item.snapshot
            step_t0 = time.perf_counter_ns()
            try:
                validated_snap = book.update(snap)
            except InvalidMarketDataError as exc:
                exec_engine.cancel_all_open(snap.sequence_id, snap.timestamp, reason=f"Invalid market data: {exc}")
                continue

            if book.has_valid_book:
                last_valid_mid = book.mid_price()

            # 1. Process fills on resting orders from prior step against current snapshot
            extra_fills = list(injected_duplicates.get(snap.sequence_id, [])) if injected_duplicates else []
            fill_results = exec_engine.process_venue_fills(
                validated_snap,
                inventory=inventory,
                injected_fills=extra_fills,
            )
            for fill, res in fill_results:
                if res.accepted:
                    pnl_ledger.record_fill(fill)
                    tox_detector.record_fill(
                        sequence_id=fill.sequence_id,
                        timestamp=fill.timestamp,
                        side=fill.side,
                        price=fill.price,
                        quantity=fill.quantity,
                    )

            # 2. Extract strictly causal features
            features: MarketFeatures = analyzer.analyze(book)

            # 3. Strategy decision
            s_t0 = time.perf_counter_ns()
            strat_decision = strategy.generate_quotes(features, inventory)
            s_t1 = time.perf_counter_ns()
            strategy_latencies.append(s_t1 - s_t0)

            # Allow controlled recovery check when kill switch is active
            if risk_mgr.kill_switch_active:
                risk_mgr.attempt_recovery(
                    current_pnl=inventory.net_pnl(last_valid_mid),
                    volatility=features.rolling_volatility,
                )

            # 4. Independent Risk Engine gatekeeping (strict override)
            # When strategy performs full quote refresh, stale orders are replaced, so only count
            # non-replaced exposure; otherwise include all resting open orders.
            if strat_decision.cancel_existing:
                open_count_for_risk = 0
                open_buy_q = Decimal("0")
                open_sell_q = Decimal("0")
            else:
                open_count_for_risk = len(order_mgr.active_orders())
                open_buy_q, open_sell_q = order_mgr.open_exposure_quantities()

            r_t0 = time.perf_counter_ns()
            risk_decision = risk_mgr.evaluate_quotes(
                intents=list(strat_decision.order_intents),
                inventory=inventory,
                features=features,
                open_order_count=open_count_for_risk,
                open_buy_qty=open_buy_q,
                open_sell_qty=open_sell_q,
            )
            r_t1 = time.perf_counter_ns()
            risk_latencies.append(r_t1 - r_t0)

            # 5. Execution engine applies risk-approved orders
            exec_engine.execute_risk_decision(
                decision=risk_decision,
                sequence_id=snap.sequence_id,
                timestamp=snap.timestamp,
                cancel_existing=strat_decision.cancel_existing,
            )

            # 6. Mark-to-market ledger and reconciliation check
            mark_px = features.mid_price if features.mid_price > Decimal("0") else last_valid_mid
            pnl_snap = pnl_ledger.record_mark(snap.sequence_id, snap.timestamp, mark_px, inventory)
            recon_err = pnl_ledger.verify_reconciliation(mark_px, inventory)
            if recon_err > max_recon_error:
                max_recon_error = recon_err

            inv_snap = inventory.snapshot(mark_px)
            tox = strat_decision.toxicity
            tox_score = tox.score if tox is not None else 0.0
            tox_level = tox.level.value if tox is not None else ToxicityLevel.LOW.value
            rec_action = tox.recommended_action if tox is not None else "Toxicity detector disabled"

            # Toxicity classification confusion matrix against synthetic ground truth
            predicted_toxic = tox is not None and tox.level in (
                ToxicityLevel.MODERATE,
                ToxicityLevel.HIGH,
                ToxicityLevel.CRITICAL,
            )
            if item.is_toxic_ground_truth and predicted_toxic:
                confusion["tp"] += 1
            elif (not item.is_toxic_ground_truth) and predicted_toxic:
                confusion["fp"] += 1
            elif (not item.is_toxic_ground_truth) and (not predicted_toxic):
                confusion["tn"] += 1
            else:
                confusion["fn"] += 1

            step_t1 = time.perf_counter_ns()
            total_latencies.append(step_t1 - step_t0)

            q = strat_decision.quote
            approved_buy = next((o for o in risk_decision.approved_orders if o.side.value == "BUY"), None)
            approved_sell = next((o for o in risk_decision.approved_orders if o.side.value == "SELL"), None)

            step_records.append(
                StepRecord(
                    sequence_id=snap.sequence_id,
                    timestamp=snap.timestamp,
                    regime_label=item.regime_label,
                    market_regime=features.regime.value,
                    is_toxic_ground_truth=item.is_toxic_ground_truth,
                    mid_price=float(mark_px),
                    best_bid=float(book.best_bid) if book.has_valid_book else 0.0,
                    best_ask=float(book.best_ask) if book.has_valid_book else 0.0,
                    market_spread=float(features.spread),
                    fair_value=float(strat_decision.fair_value.fair_value),
                    reservation_price=float(q.reservation_price),
                    quoted_bid=float(approved_buy.price) if approved_buy else None,
                    quoted_ask=float(approved_sell.price) if approved_sell else None,
                    quoted_bid_qty=float(approved_buy.quantity) if approved_buy else 0.0,
                    quoted_ask_qty=float(approved_sell.quantity) if approved_sell else 0.0,
                    dynamic_spread=float(q.dynamic_spread),
                    order_book_imbalance=features.order_book_imbalance,
                    trade_flow_imbalance=features.trade_flow_imbalance,
                    rolling_volatility=features.rolling_volatility,
                    toxicity_score=tox_score,
                    toxicity_level=tox_level,
                    toxicity_components=dict(tox.components) if tox is not None else {},
                    position=float(inv_snap.position),
                    gross_exposure=float(inv_snap.gross_exposure),
                    net_exposure=float(inv_snap.net_exposure),
                    utilization=inv_snap.position_utilization,
                    realized_pnl=float(pnl_snap.realized_pnl),
                    unrealized_pnl=float(pnl_snap.unrealized_pnl),
                    net_pnl=float(pnl_snap.net_pnl),
                    drawdown=float(risk_decision.drawdown),
                    kill_switch_active=risk_decision.kill_switch_active,
                    strategy_explanation=strat_decision.explanation,
                    recommended_action=rec_action,
                )
            )

        metrics = compute_metrics(
            pnl_history=pnl_ledger.history,
            orders=order_mgr.all_orders(),
            fills=exec_engine.fill_processor.processed_fills,
            max_position=float(lim_cfg["max_position"]),
            adverse_selection_cost=tox_detector.total_adverse_cost_dollars,
            duplicate_fills_blocked=exec_engine.fill_processor.duplicate_count,
            risk_incidents=len(risk_mgr.incidents),
            decision_latencies_ns=total_latencies,
            periods_per_year=float(sim_cfg.get("annualization_periods_per_year", 252.0)),
        )

        return SimulationResult(
            strategy_mode=strategy_mode,
            scenario_name=scenario_name,
            seed=seed,
            steps=step_records,
            pnl_history=pnl_ledger.history,
            execution_events=exec_engine.events,
            metrics=metrics,
            reconciliation_max_error=max_recon_error,
            toxicity_confusion=confusion,
            adverse_selection_events=tox_detector.recent_adverse_events,
            total_runtime_seconds=time.perf_counter() - t_start,
            strategy_latencies_ns=strategy_latencies,
            risk_latencies_ns=risk_latencies,
        )
