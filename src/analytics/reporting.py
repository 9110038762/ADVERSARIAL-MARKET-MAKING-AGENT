"""Quantitative backtest comparison and JSON/CSV reporting utilities."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.simulation.market_generator import GeneratedStep
from src.simulation.simulator import MarketSimulator, SimulationResult
from src.strategy.market_maker import StrategyMode


def compare_strategies(
    settings: dict[str, Any],
    risk_config: dict[str, Any],
    market_steps: list[GeneratedStep],
    scenario_name: str = "mixed_realistic",
    seed: int = 42,
) -> dict[StrategyMode, SimulationResult]:
    """Run all three benchmark strategies on identical seeded market steps."""
    results: dict[StrategyMode, SimulationResult] = {}
    for mode in (
        StrategyMode.FIXED_SPREAD,
        StrategyMode.ADAPTIVE_NO_TOXICITY,
        StrategyMode.ADVERSARIAL_AGENT,
    ):
        sim = MarketSimulator(settings=settings, risk_config=risk_config, seed_override=seed)
        results[mode] = sim.run(
            market_steps=market_steps,
            strategy_mode=mode,
            scenario_name=scenario_name,
        )
    return results


def comparison_dataframe(results: dict[StrategyMode, SimulationResult]) -> pd.DataFrame:
    """Build a summary comparison DataFrame across strategy modes."""
    rows: list[dict[str, Any]] = []
    for mode, res in results.items():
        m = res.metrics
        rows.append(
            {
                "strategy": mode.value,
                "scenario": res.scenario_name,
                "gross_pnl": round(m.gross_pnl, 4),
                "net_pnl": round(m.net_pnl, 4),
                "realized_pnl": round(m.realized_pnl, 4),
                "unrealized_pnl": round(m.unrealized_pnl, 4),
                "sharpe_ratio": round(m.sharpe_ratio, 4),
                "max_drawdown": round(m.max_drawdown, 4),
                "fill_rate": round(m.fill_rate, 4),
                "win_rate": round(m.win_rate, 4),
                "avg_spread_captured_bps": round(m.avg_spread_captured_bps, 4),
                "inventory_utilization_avg": round(m.inventory_utilization_avg, 4),
                "inventory_volatility": round(m.inventory_volatility, 4),
                "adverse_selection_cost": round(m.adverse_selection_cost, 4),
                "order_rejection_rate": round(m.order_rejection_rate, 4),
                "total_orders": m.total_orders,
                "total_fills": m.total_fills,
                "risk_incidents": m.risk_incidents,
                "avg_latency_us": round(m.avg_decision_latency_us, 2),
                "p95_latency_us": round(m.p95_decision_latency_us, 2),
                "p99_latency_us": round(m.p99_decision_latency_us, 2),
            }
        )
    return pd.DataFrame(rows)


def export_simulation_report(
    results: dict[StrategyMode, SimulationResult],
    output_dir: str | Path = "results",
) -> tuple[Path, Path]:
    """Save comparison CSV and detailed JSON summary into `results/`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = comparison_dataframe(results)
    csv_path = out_dir / "strategy_comparison.csv"
    df.to_csv(csv_path, index=False)

    payload: dict[str, Any] = {}
    for mode, res in results.items():
        payload[mode.value] = {
            "scenario": res.scenario_name,
            "seed": res.seed,
            "runtime_seconds": round(res.total_runtime_seconds, 6),
            "reconciliation_max_error": str(res.reconciliation_max_error),
            "toxicity_confusion": res.toxicity_confusion,
            "metrics": asdict(res.metrics),
        }

    json_path = out_dir / "backtest_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, json_path
