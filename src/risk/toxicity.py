"""Toxic order-flow and adverse-selection detection engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
import math
from typing import Optional

from src.market.market_analyzer import MarketFeatures
from src.market.market_data import Side


class ToxicityLevel(str, Enum):
    """Discrete toxicity regime derived from the composite 0-100 heuristic score."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class FillObservation:
    """Recorded fill monitored for post-fill adverse selection."""

    sequence_id: int
    timestamp: float
    side: Side
    price: float
    quantity: float
    evaluated: bool = False


@dataclass(frozen=True, slots=True)
class AdverseSelectionEvent:
    """Recorded adverse post-fill price movement."""

    sequence_id: int
    timestamp: float
    fill_side: Side
    fill_price: float
    mark_price: float
    adverse_bps: float


@dataclass(frozen=True, slots=True)
class ToxicityAssessment:
    """Full explainable toxicity assessment at a single decision tick."""

    sequence_id: int
    score: float
    raw_score: float
    level: ToxicityLevel
    toxic_direction: Side
    spread_multiplier: float
    size_multiplier: float
    cancel_outstanding: bool
    protective_mode: bool
    recommended_action: str
    components: dict[str, float]
    adverse_selection_ewma_bps: float
    cooldown_remaining: int


@dataclass(slots=True)
class ToxicityDetector:
    """
    Deterministic heuristic toxic order-flow and adverse-selection detector.

    NOTE: The 0-100 toxicity score is a weighted composite of normalized microstructure
    indicators and realized post-fill adverse drift; it is an interpretable heuristic
    risk score rather than a calibrated posterior probability.
    """

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "order_book_imbalance": 0.15,
            "order_flow_imbalance": 0.20,
            "short_term_volatility": 0.15,
            "trade_intensity": 0.15,
            "price_momentum": 0.15,
            "aggressive_direction": 0.10,
            "adverse_selection_cost": 0.10,
        }
    )
    moderate_threshold: float = 25.0
    high_threshold: float = 50.0
    critical_threshold: float = 75.0
    hysteresis_margin: float = 5.0
    recovery_cooldown_ticks: int = 5
    spread_multipliers: dict[ToxicityLevel, float] = field(
        default_factory=lambda: {
            ToxicityLevel.LOW: 1.0,
            ToxicityLevel.MODERATE: 1.6,
            ToxicityLevel.HIGH: 2.8,
            ToxicityLevel.CRITICAL: 5.0,
        }
    )
    size_multipliers: dict[ToxicityLevel, float] = field(
        default_factory=lambda: {
            ToxicityLevel.LOW: 1.0,
            ToxicityLevel.MODERATE: 0.8,
            ToxicityLevel.HIGH: 0.4,
            ToxicityLevel.CRITICAL: 0.2,
        }
    )

    # Normalization scales for bounded [0, 1] heuristic sub-signals
    vol_scale: float = 0.0045
    vol_baseline: float = 0.0010
    intensity_scale: float = 28.0
    intensity_baseline: float = 10.0
    momentum_scale: float = 0.0080
    momentum_baseline: float = 0.0020
    adverse_bps_scale: float = 15.0
    adverse_bps_baseline: float = 1.5
    post_fill_horizon_ticks: int = 3

    _current_level: ToxicityLevel = field(default=ToxicityLevel.LOW, init=False)
    _cooldown_remaining: int = field(default=0, init=False)
    _pending_fills: deque[FillObservation] = field(default_factory=lambda: deque(maxlen=100), init=False)
    _adverse_events: deque[AdverseSelectionEvent] = field(default_factory=lambda: deque(maxlen=200), init=False)
    _adverse_ewma_bps: float = field(default=0.0, init=False)
    _total_adverse_cost_dollars: float = field(default=0.0, init=False)
    _score_ewma: Optional[float] = field(default=None, init=False)

    def __post_init__(self) -> None:
        total_w = sum(self.weights.values())
        if total_w <= 0.0:
            raise ValueError("Toxicity weights must sum to a positive number")
        if not (0.0 < self.moderate_threshold < self.high_threshold < self.critical_threshold <= 100.0):
            raise ValueError("Toxicity thresholds must satisfy 0 < moderate < high < critical <= 100")

    def record_fill(
        self,
        sequence_id: int,
        timestamp: float,
        side: Side,
        price: Decimal,
        quantity: Decimal,
    ) -> None:
        """Register an agent fill so post-fill adverse selection can be measured."""
        if side not in (Side.BUY, Side.SELL):
            return
        self._pending_fills.append(
            FillObservation(
                sequence_id=sequence_id,
                timestamp=timestamp,
                side=side,
                price=float(price),
                quantity=float(quantity),
            )
        )

    def update_post_fill_drift(self, sequence_id: int, timestamp: float, mid_price: Decimal) -> None:
        """Evaluate realized adverse drift on prior fills once horizon ticks elapse."""
        mid_f = float(mid_price)
        if mid_f <= 0.0 or not self._pending_fills:
            return

        remaining: deque[FillObservation] = deque(maxlen=100)
        for obs in self._pending_fills:
            if (sequence_id - obs.sequence_id) >= self.post_fill_horizon_ticks:
                if obs.side == Side.BUY:
                    adverse_ret = max(0.0, (obs.price - mid_f) / obs.price)
                else:
                    adverse_ret = max(0.0, (mid_f - obs.price) / obs.price)
                adverse_bps = adverse_ret * 10000.0
                self._adverse_ewma_bps = (0.7 * self._adverse_ewma_bps) + (0.3 * adverse_bps)
                self._total_adverse_cost_dollars += adverse_ret * obs.price * obs.quantity
                if adverse_bps > 1.0:
                    self._adverse_events.append(
                        AdverseSelectionEvent(
                            sequence_id=sequence_id,
                            timestamp=timestamp,
                            fill_side=obs.side,
                            fill_price=obs.price,
                            mark_price=mid_f,
                            adverse_bps=adverse_bps,
                        )
                    )
            else:
                remaining.append(obs)
        self._pending_fills = remaining

    def assess(self, features: MarketFeatures) -> ToxicityAssessment:
        """Compute normalized toxicity sub-signals, composite score, and state with hysteresis."""
        if features.mid_price > Decimal("0"):
            self.update_post_fill_drift(features.sequence_id, features.timestamp, features.mid_price)

        raw_obi = max(abs(features.order_book_imbalance), abs(features.multi_level_imbalance))
        obi_sig = min(1.0, max(0.0, (raw_obi - 0.30) / 0.55))

        raw_ofi = abs(features.trade_flow_imbalance)
        ofi_sig = min(1.0, max(0.0, (raw_ofi - 0.25) / 0.65))

        vol_level = max(
            0.0,
            (features.short_term_volatility - self.vol_baseline)
            / max(1e-9, self.vol_scale - self.vol_baseline),
        )
        vol_spike = max(0.0, (features.volatility_ratio - 1.35) / 1.5)
        vol_sig = min(1.0, 0.70 * vol_level + 0.30 * vol_spike)

        intensity_sig = min(
            1.0,
            max(
                0.0,
                (features.trade_intensity - self.intensity_baseline)
                / max(1e-9, self.intensity_scale - self.intensity_baseline),
            ),
        )
        mom_sig = min(
            1.0,
            max(
                0.0,
                (abs(features.short_term_momentum) - self.momentum_baseline)
                / max(1e-9, self.momentum_scale - self.momentum_baseline),
            ),
        )

        # Aggressive trade alignment: strong directional flow aligned with momentum and book imbalance
        dir_alignment = 0.0
        if features.last_trade_side == Side.BUY and features.trade_flow_imbalance > 0.25:
            dir_alignment = max(0.0, features.trade_flow_imbalance - 0.25) / 0.75 * 0.65 + (
                0.35 if features.short_term_momentum > self.momentum_baseline else 0.0
            )
        elif features.last_trade_side == Side.SELL and features.trade_flow_imbalance < -0.25:
            dir_alignment = max(0.0, -features.trade_flow_imbalance - 0.25) / 0.75 * 0.65 + (
                0.35 if features.short_term_momentum < -self.momentum_baseline else 0.0
            )
        aggr_sig = min(1.0, max(0.0, dir_alignment))

        adv_sig = min(
            1.0,
            max(
                0.0,
                (self._adverse_ewma_bps - self.adverse_bps_baseline)
                / max(1e-9, self.adverse_bps_scale - self.adverse_bps_baseline),
            ),
        )

        components = {
            "order_book_imbalance": obi_sig,
            "order_flow_imbalance": ofi_sig,
            "short_term_volatility": vol_sig,
            "trade_intensity": intensity_sig,
            "price_momentum": mom_sig,
            "aggressive_direction": aggr_sig,
            "adverse_selection_cost": adv_sig,
        }

        weight_sum = sum(self.weights.values())
        weighted_avg = sum(self.weights[k] * components[k] for k in self.weights) / weight_sum
        raw_score = max(0.0, min(100.0, weighted_avg * 100.0))

        # Mild smoothing prevents 1-tick noise while reacting fast to surges
        if self._score_ewma is None:
            smoothed_score = raw_score
        else:
            alpha = 0.65 if raw_score > self._score_ewma else 0.35
            smoothed_score = (alpha * raw_score) + ((1.0 - alpha) * self._score_ewma)
        self._score_ewma = max(0.0, min(100.0, smoothed_score))

        score = self._score_ewma
        new_level = self._transition_with_hysteresis(score)
        toxic_dir = self._infer_toxic_direction(features)

        spread_mult = self.spread_multipliers[new_level]
        size_mult = self.size_multipliers[new_level]
        cancel_outstanding = new_level == ToxicityLevel.CRITICAL
        protective_mode = new_level == ToxicityLevel.CRITICAL

        action_map = {
            ToxicityLevel.LOW: "Normal two-sided market-making",
            ToxicityLevel.MODERATE: "Widen spreads and slightly trim quote sizes",
            ToxicityLevel.HIGH: "Substantially widen spreads, cut sizes, skew away from toxic flow",
            ToxicityLevel.CRITICAL: "Cancel risky outstanding quotes; protective unwind-only quoting",
        }

        return ToxicityAssessment(
            sequence_id=features.sequence_id,
            score=score,
            raw_score=raw_score,
            level=new_level,
            toxic_direction=toxic_dir,
            spread_multiplier=spread_mult,
            size_multiplier=size_mult,
            cancel_outstanding=cancel_outstanding,
            protective_mode=protective_mode,
            recommended_action=action_map[new_level],
            components=components,
            adverse_selection_ewma_bps=self._adverse_ewma_bps,
            cooldown_remaining=self._cooldown_remaining,
        )

    def _raw_level(self, score: float) -> ToxicityLevel:
        if score >= self.critical_threshold:
            return ToxicityLevel.CRITICAL
        if score >= self.high_threshold:
            return ToxicityLevel.HIGH
        if score >= self.moderate_threshold:
            return ToxicityLevel.MODERATE
        return ToxicityLevel.LOW

    def _transition_with_hysteresis(self, score: float) -> ToxicityLevel:
        rank = {
            ToxicityLevel.LOW: 0,
            ToxicityLevel.MODERATE: 1,
            ToxicityLevel.HIGH: 2,
            ToxicityLevel.CRITICAL: 3,
        }
        candidate = self._raw_level(score)

        # Escalate immediately on danger
        if rank[candidate] > rank[self._current_level]:
            self._current_level = candidate
            self._cooldown_remaining = self.recovery_cooldown_ticks
            return self._current_level

        # Hold current level if cooldown hasn't elapsed
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        if rank[candidate] < rank[self._current_level] and self._cooldown_remaining == 0:
            # Check hysteresis margin below the current level's entry threshold
            entry_threshold = {
                ToxicityLevel.MODERATE: self.moderate_threshold,
                ToxicityLevel.HIGH: self.high_threshold,
                ToxicityLevel.CRITICAL: self.critical_threshold,
            }.get(self._current_level, 0.0)

            if score <= (entry_threshold - self.hysteresis_margin):
                # Step down one level at a time for smooth recovery
                step_down = {
                    ToxicityLevel.CRITICAL: ToxicityLevel.HIGH,
                    ToxicityLevel.HIGH: ToxicityLevel.MODERATE,
                    ToxicityLevel.MODERATE: ToxicityLevel.LOW,
                    ToxicityLevel.LOW: ToxicityLevel.LOW,
                }[self._current_level]
                self._current_level = step_down
                if step_down != ToxicityLevel.LOW:
                    self._cooldown_remaining = self.recovery_cooldown_ticks

        return self._current_level

    def _infer_toxic_direction(self, features: MarketFeatures) -> Side:
        directional_score = (
            0.45 * features.trade_flow_imbalance
            + 0.35 * features.multi_level_imbalance
            + 0.20 * math.tanh(features.short_term_momentum / max(1e-6, self.momentum_scale))
        )
        if directional_score > 0.20:
            return Side.BUY
        if directional_score < -0.20:
            return Side.SELL
        return Side.UNKNOWN

    @property
    def recent_adverse_events(self) -> list[AdverseSelectionEvent]:
        return list(self._adverse_events)

    @property
    def total_adverse_cost_dollars(self) -> float:
        return self._total_adverse_cost_dollars
