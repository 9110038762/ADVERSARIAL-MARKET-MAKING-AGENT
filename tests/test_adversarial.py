"""Tests verifying all 15 adversarial stress scenarios."""

from pathlib import Path

from src.simulation.adversarial_scenarios import run_all_adversarial_scenarios
from src.utils.validation import load_yaml_config


def test_all_15_adversarial_stress_scenarios_pass_invariants() -> None:
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml_config(root / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(root / "config" / "risk_limits.yaml")

    outcomes = run_all_adversarial_scenarios(settings=settings, risk_config=risk_cfg, seed=42)
    assert len(outcomes) == 15
    for out in outcomes:
        assert out.inventory_violations == 0, f"Scenario {out.scenario_id} ({out.name}) violated inventory"
        assert out.passed_invariants, f"Scenario {out.scenario_id} ({out.name}) failed: {out.notes}"
