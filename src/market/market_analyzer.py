"""Quantitative market microstructure feature extraction and regime classification."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Optional

from src.market.market_data import Side, TradeEvent
from src.market.order_book import OrderBook
from src.market.volatility import VolatilityEstimator


class MarketRegime(str, Enum):
    """Interpretable market state derived strictly from causal microstructure metrics."""

    NORMAL = "NORMAL"
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_LIQUIDITY = "LOW_LIQUIDITY"
    HALTED = "HALTED"


@dataclass(frozen=True, slots=True)
class MarketFeatures:
    """Causal market snapshot features at a single decision timestamp."""

    sequence_id: int
    timestamp: float
    mid_price: Decimal
    weighted_mid_price: Decimal
    spread: Decimal
    spread_bps: float
    order_book_imbalance: float
    multi_level_imbalance: float
    trade_flow_imbalance: float
    trade_intensity: float
    short_term_momentum: float
    rolling_volatility: float
    short_term_volatility: float
    volatility_ratio: float
    bid_depth: Decimal
    ask_depth: Decimal
    liquidity_score: float
    last_trade_side: Side
    last_trade_qty: Decimal
    regime: MarketRegime


@dataclass(slots=True)
class MarketAnalyzer:
    """Computes causal order-book, trade-flow, momentum, and regime features."""

    volatility_window: int = 30
    momentum_window: int = 10
    trade_flow_window: int = 30
    baseline_depth: float = 100.0
    high_vol_threshold: float = 0.008
    low_liquidity_threshold: float = 0.25
    trend_momentum_threshold: float = 0.004
    _vol_estimator: VolatilityEstimator = field(init=False)
    _trade_window: deque[tuple[float, Side, float]] = field(init=False)
    _prev_mid_price: Optional[Decimal] = field(default=None, init=False)
    _last_processed_seq: Optional[int] = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._vol_estimator = VolatilityEstimator(
            window=self.volatility_window,
            short_window=max(2, min(self.momentum_window, self.volatility_window)),
        )
        self._trade_window = deque(maxlen=self.trade_flow_window)

    def analyze(self, book: OrderBook) -> MarketFeatures:
        """Compute causal microstructure features from the current OrderBook state."""
        snap = book.current_snapshot
        if snap is None:
            raise ValueError("Cannot analyze an empty OrderBook with no snapshot")

        if snap.is_halted or not book.has_valid_book:
            fallback_mid = self._prev_mid_price or Decimal("0")
            return MarketFeatures(
                sequence_id=snap.sequence_id,
                timestamp=snap.timestamp,
                mid_price=fallback_mid,
                weighted_mid_price=fallback_mid,
                spread=Decimal("0"),
                spread_bps=0.0,
                order_book_imbalance=0.0,
                multi_level_imbalance=0.0,
                trade_flow_imbalance=0.0,
                trade_intensity=0.0,
                short_term_momentum=0.0,
                rolling_volatility=self._vol_estimator.rolling_volatility(),
                short_term_volatility=self._vol_estimator.short_term_volatility(),
                volatility_ratio=self._vol_estimator.volatility_ratio(),
                bid_depth=Decimal("0"),
                ask_depth=Decimal("0"),
                liquidity_score=0.0,
                last_trade_side=Side.UNKNOWN,
                last_trade_qty=Decimal("0"),
                regime=MarketRegime.HALTED,
            )

        mid = book.mid_price()
        wmid = book.weighted_mid_price()
        spread = book.spread()
        spread_bps = book.spread_bps()
        obi = book.order_book_imbalance()
        multi_obi = book.multi_level_imbalance()
        bid_depth, ask_depth = book.total_depth()

        # Avoid double-counting if analyze() is called twice on the same snapshot
        is_new_seq = self._last_processed_seq != snap.sequence_id
        if is_new_seq:
            self._vol_estimator.update(float(mid))
            if snap.last_trade is not None:
                inferred_side = self._resolve_trade_side(snap.last_trade, self._prev_mid_price or mid)
                self._trade_window.append(
                    (snap.timestamp, inferred_side, float(snap.last_trade.quantity))
                )
            self._prev_mid_price = mid
            self._last_processed_seq = snap.sequence_id

        tfi = self._compute_trade_flow_imbalance()
        intensity = self._compute_trade_intensity(snap.timestamp)
        momentum = self._vol_estimator.cumulative_return(self.momentum_window)
        roll_vol = self._vol_estimator.rolling_volatility()
        short_vol = self._vol_estimator.short_term_volatility()
        vol_ratio = self._vol_estimator.volatility_ratio()

        total_depth = float(bid_depth + ask_depth)
        liquidity_score = min(1.0, max(0.0, total_depth / max(1e-9, self.baseline_depth)))

        last_side = Side.UNKNOWN
        last_qty = Decimal("0")
        if snap.last_trade is not None:
            last_side = self._resolve_trade_side(snap.last_trade, mid)
            last_qty = snap.last_trade.quantity

        regime = self._classify_regime(
            rolling_vol=roll_vol,
            short_vol=short_vol,
            momentum=momentum,
            liquidity_score=liquidity_score,
        )

        return MarketFeatures(
            sequence_id=snap.sequence_id,
            timestamp=snap.timestamp,
            mid_price=mid,
            weighted_mid_price=wmid,
            spread=spread,
            spread_bps=spread_bps,
            order_book_imbalance=obi,
            multi_level_imbalance=multi_obi,
            trade_flow_imbalance=tfi,
            trade_intensity=intensity,
            short_term_momentum=momentum,
            rolling_volatility=roll_vol,
            short_term_volatility=short_vol,
            volatility_ratio=vol_ratio,
            bid_depth=bid_depth,
            ask_depth=ask_depth,
            liquidity_score=liquidity_score,
            last_trade_side=last_side,
            last_trade_qty=last_qty,
            regime=regime,
        )

    def _resolve_trade_side(self, trade: TradeEvent, ref_mid: Decimal) -> Side:
        if trade.side != Side.UNKNOWN:
            return trade.side
        if trade.price > ref_mid:
            return Side.BUY
        if trade.price < ref_mid:
            return Side.SELL
        return Side.UNKNOWN

    def _compute_trade_flow_imbalance(self) -> float:
        if not self._trade_window:
            return 0.0
        buy_vol = sum(qty for _, side, qty in self._trade_window if side == Side.BUY)
        sell_vol = sum(qty for _, side, qty in self._trade_window if side == Side.SELL)
        denom = buy_vol + sell_vol
        if denom <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, (buy_vol - sell_vol) / denom))

    def _compute_trade_intensity(self, current_ts: float) -> float:
        if len(self._trade_window) < 2:
            return float(self._trade_window[0][2]) if self._trade_window else 0.0
        earliest_ts = self._trade_window[0][0]
        elapsed = max(1.0, current_ts - earliest_ts)
        # Volume-weighted arrival rate (units traded per second)
        total_vol = sum(qty for _, _, qty in self._trade_window)
        return total_vol / elapsed

    def _classify_regime(
        self,
        rolling_vol: float,
        short_vol: float,
        momentum: float,
        liquidity_score: float,
    ) -> MarketRegime:
        if liquidity_score < self.low_liquidity_threshold:
            return MarketRegime.LOW_LIQUIDITY
        if max(rolling_vol, short_vol) >= self.high_vol_threshold:
            return MarketRegime.HIGH_VOLATILITY
        if momentum >= self.trend_momentum_threshold:
            return MarketRegime.TRENDING_UP
        if momentum <= -self.trend_momentum_threshold:
            return MarketRegime.TRENDING_DOWN
        return MarketRegime.NORMAL
