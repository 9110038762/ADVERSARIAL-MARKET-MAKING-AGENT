"""CLI entrypoint for local deterministic simulation, backtesting, stress tests, and benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

from src.analytics.reporting import compare_strategies, comparison_dataframe, export_simulation_report
from src.simulation.adversarial_scenarios import run_all_adversarial_scenarios
from src.simulation.market_generator import generate_synthetic_market, load_market_csv, save_market_csv
from src.simulation.simulator import MarketSimulator
from src.strategy.market_maker import StrategyMode
from src.utils.validation import load_yaml_config, to_decimal


def ensure_sample_data(settings: dict, data_path: Path) -> list:
    """Load sample market CSV if present, otherwise generate and save synthetic sample data."""
    tick_size = to_decimal(settings["instrument"]["tick_size"], "tick_size")
    if data_path.exists():
        return load_market_csv(data_path, tick_size=tick_size)

    sim_cfg = settings["simulation"]
    steps = generate_synthetic_market(
        num_steps=int(sim_cfg["num_steps"]),
        seed=int(sim_cfg["random_seed"]),
        symbol=str(settings["instrument"]["symbol"]),
        initial_price=to_decimal(sim_cfg["initial_mid_price"], "initial_mid_price"),
        tick_size=tick_size,
        dt_seconds=float(sim_cfg["dt_seconds"]),
        scenario="mixed_realistic",
    )
    save_market_csv(steps, data_path)
    return steps


def cmd_run(args: argparse.Namespace) -> int:
    settings = load_yaml_config(args.config)
    risk_cfg = load_yaml_config(args.risk_config)
    data_path = Path(args.data)

    print("=== Yubi Adversarial Market-Making Agent (Local Deterministic Simulation) ===")
    print("NOTICE: Running on SYNTHETIC local market data (no external Yubi API claimed).")

    steps = ensure_sample_data(settings, data_path)
    seed = int(settings["simulation"]["random_seed"])
    results = compare_strategies(
        settings=settings,
        risk_config=risk_cfg,
        market_steps=steps,
        scenario_name="mixed_realistic_sample",
        seed=seed,
    )
    csv_path, json_path = export_simulation_report(results, output_dir=args.output_dir)

    df = comparison_dataframe(results)
    print("\n--- Strategy Comparison (Identical Seeded Tape) ---")
    print(df.to_string(index=False))

    adv = results[StrategyMode.ADVERSARIAL_AGENT]
    tp = adv.toxicity_confusion["tp"]
    fp = adv.toxicity_confusion["fp"]
    fn = adv.toxicity_confusion["fn"]
    tn = adv.toxicity_confusion["tn"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    print(
        f"\nToxicity Confusion Matrix (ADVERSARIAL_AGENT): "
        f"TP={tp}, FP={fp}, TN={tn}, FN={fn} | Precision={precision:.3f}, Recall={recall:.3f}"
    )
    print(f"Accounting Max Reconciliation Error: {adv.reconciliation_max_error}")

    stress = run_all_adversarial_scenarios(settings=settings, risk_config=risk_cfg, seed=seed)
    stress_df = pd.DataFrame([asdict(s) for s in stress])
    stress_csv = Path(args.output_dir) / "adversarial_stress_results.csv"
    stress_df.to_csv(stress_csv, index=False)

    print("\n--- 15 Adversarial Stress Scenarios ---")
    print(
        stress_df[
            [
                "scenario_id",
                "name",
                "net_pnl",
                "max_drawdown",
                "inventory_violations",
                "peak_toxicity_score",
                "passed_invariants",
            ]
        ].to_string(index=False)
    )

    all_passed = all(s.passed_invariants for s in stress)
    print(f"\nExported reports: {csv_path}, {json_path}, {stress_csv}")
    print(f"All 15 adversarial scenario invariants passed: {all_passed}")
    return 0 if all_passed else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    settings = load_yaml_config(args.config)
    risk_cfg = load_yaml_config(args.risk_config)
    seed = int(settings["simulation"]["random_seed"])
    num_events = int(args.events)

    steps = generate_synthetic_market(
        num_steps=num_events,
        seed=seed,
        symbol=str(settings["instrument"]["symbol"]),
        initial_price=to_decimal(settings["simulation"]["initial_mid_price"], "initial_mid_price"),
        tick_size=to_decimal(settings["instrument"]["tick_size"], "tick_size"),
        scenario="mixed_realistic",
    )

    sim = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=seed)
    t0 = time.perf_counter()
    res = sim.run(steps, StrategyMode.ADVERSARIAL_AGENT, scenario_name=f"benchmark_{num_events}")
    elapsed = time.perf_counter() - t0

    strat_us = np.array(res.strategy_latencies_ns, dtype=float) / 1000.0
    risk_us = np.array(res.risk_latencies_ns, dtype=float) / 1000.0
    total_us = np.array([res.metrics.avg_decision_latency_us], dtype=float)
    del total_us

    report = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "events_processed": len(res.steps),
        "total_runtime_seconds": round(elapsed, 4),
        "throughput_events_per_sec": round(len(res.steps) / max(1e-9, elapsed), 2),
        "strategy_latency_us": {
            "p50": round(float(np.percentile(strat_us, 50)), 2),
            "p95": round(float(np.percentile(strat_us, 95)), 2),
            "p99": round(float(np.percentile(strat_us, 99)), 2),
        },
        "risk_latency_us": {
            "p50": round(float(np.percentile(risk_us, 50)), 2),
            "p95": round(float(np.percentile(risk_us, 95)), 2),
            "p99": round(float(np.percentile(risk_us, 99)), 2),
        },
        "end_to_end_step_latency_us": {
            "avg": round(res.metrics.avg_decision_latency_us, 2),
            "p95": round(res.metrics.p95_decision_latency_us, 2),
            "p99": round(res.metrics.p99_decision_latency_us, 2),
        },
        "metrics": asdict(res.metrics),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = out_dir / "benchmark_results.json"
    bench_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Performance & Latency Benchmark ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved benchmark report to {bench_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Yubi Adversarial Market-Making Agent")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--risk-config", default="config/risk_limits.yaml")
    parser.add_argument("--data", default="data/sample_market_data.csv")
    parser.add_argument("--output-dir", default="results")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="Run full simulation, strategy comparison, and 15 stress scenarios")
    bench = sub.add_parser("benchmark", help="Benchmark throughput and p50/p95/p99 latencies")
    bench.add_argument("--events", type=int, default=5000)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "benchmark":
        return cmd_benchmark(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
