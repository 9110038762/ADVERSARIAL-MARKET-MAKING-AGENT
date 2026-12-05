"""Deterministic causal fair-value estimator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from src.market.market_analyzer import MarketFeatures
from src.utils.validation import to_decimal


@dataclass(frozen=True, slots=True)
class FairValueEstimate:
    """Fair value output with decomposed causal contributions."""

    fair_value: Decimal
    baseline_mid_imbalance: Decimal
    weighted_mid_anchor: float
    imbalance_adjustment: float
    flow_adjustment: float
    momentum_adjustment: float
    damping_factor: float


@dataclass(slots=True)
class FairValueEngine:
    """
    Deterministic causal fair-value estimator.

    Mathematical Formulation:
        Baseline: F_0 = M + alpha * I * max(spread, tick)
        Enhanced:
            anchor = (1 - w_wm) * M + w_wm * WM
            tilt   = alpha * I_multi * scale + w_flow * TFI * scale + w_mom * M * mom
            damp   = clamp(liquidity / liquidity_damping, 0.25, 1.0) / (1 + 25 * sigma)
            F      = max(min_price, anchor + damp * tilt)

    Assumptions & Limitations:
        1. Short-horizon order-book and trade-flow imbalances reflect transient supply/demand
           pressure around the latent fundamental value.
        2. During informed jump regimes, resting book imbalance can invert (spoofing or stale
           levels); the volatility-dependent damping factor attenuates directional tilts when
           volatility surges.
        3. Strictly causal: uses only `MarketFeatures` observed at or prior to decision time.
    """

    imbalance_alpha: float = 0.35
    weighted_mid_weight: float = 0.40
    momentum_weight: float = 0.25
    trade_flow_weight: float = 0.20
    liquidity_damping: float = 0.50
    tick_size: Decimal = Decimal("0.01")
    min_price: Decimal = Decimal("0.01")

    def __post_init__(self) -> None:
        self.tick_size = to_decimal(self.tick_size, "tick_size")
        self.min_price = to_decimal(self.min_price, "min_price")
        if not (0.0 <= self.weighted_mid_weight <= 1.0):
            raise ValueError("weighted_mid_weight must be in [0, 1]")

    def estimate(self, features: MarketFeatures) -> FairValueEstimate:
        """Compute fair value from causal microstructure features."""
        mid = float(features.mid_price)
        wmid = float(features.weighted_mid_price)
        if mid <= 0.0:
            raise ValueError(f"Cannot estimate fair value on non-positive mid_price={mid}")

        spread_scale = max(float(features.spread), float(self.tick_size))
        baseline = mid + self.imbalance_alpha * features.order_book_imbalance * spread_scale

        anchor = ((1.0 - self.weighted_mid_weight) * mid) + (self.weighted_mid_weight * wmid)
        imb_adj = self.imbalance_alpha * features.multi_level_imbalance * spread_scale
        flow_adj = self.trade_flow_weight * features.trade_flow_imbalance * spread_scale
        mom_adj = self.momentum_weight * mid * features.short_term_momentum

        liq_ratio = features.liquidity_score / max(0.1, self.liquidity_damping)
        liq_damp = max(0.25, min(1.0, liq_ratio))
        vol_damp = 1.0 / (1.0 + 25.0 * max(0.0, features.rolling_volatility))
        damping = liq_damp * vol_damp

        raw_fv = anchor + damping * (imb_adj + flow_adj + mom_adj)
        clamped_fv = max(float(self.min_price), raw_fv)

        # Preserve precision to two extra decimals below tick for reservation pricing
        precision = self.tick_size * Decimal("0.01")
        fv_dec = Decimal(f"{clamped_fv:.8f}").quantize(precision)
        baseline_dec = Decimal(f"{max(float(self.min_price), baseline):.8f}").quantize(precision)

        return FairValueEstimate(
            fair_value=fv_dec,
            baseline_mid_imbalance=baseline_dec,
            weighted_mid_anchor=anchor,
            imbalance_adjustment=imb_adj * damping,
            flow_adjustment=flow_adj * damping,
            momentum_adjustment=mom_adj * damping,
            damping_factor=damping,
        )
