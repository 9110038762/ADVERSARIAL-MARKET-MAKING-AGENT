"""Rolling and EWMA log-return volatility estimators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np


@dataclass(slots=True)
class VolatilityEstimator:
    """Computes log-return volatility strictly from causal historical prices."""

    window: int = 30
    short_window: int = 10
    ewma_lambda: float = 0.94
    min_volatility: float = 1e-6
    _prices: deque[float] = field(init=False)
    _returns: deque[float] = field(init=False)
    _ewma_var: Optional[float] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError(f"window must be >= 2, got {self.window}")
        if self.short_window < 2:
            raise ValueError(f"short_window must be >= 2, got {self.short_window}")
        if not (0.0 < self.ewma_lambda < 1.0):
            raise ValueError(f"ewma_lambda must be in (0, 1), got {self.ewma_lambda}")
        self._prices = deque(maxlen=self.window + 1)
        self._returns = deque(maxlen=self.window)

    def update(self, price: float) -> float:
        """Append a positive price observation and return updated rolling volatility."""
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError(f"Volatility price must be finite and positive, got {price}")

        if self._prices:
            prev_price = self._prices[-1]
            log_ret = math.log(price / prev_price)
            self._returns.append(log_ret)
            ret_sq = log_ret * log_ret
            if self._ewma_var is None:
                self._ewma_var = ret_sq
            else:
                self._ewma_var = (self.ewma_lambda * self._ewma_var) + (
                    (1.0 - self.ewma_lambda) * ret_sq
                )

        self._prices.append(price)
        return self.rolling_volatility()

    def last_return(self) -> float:
        """Return the most recent log return r_t = ln(P_t / P_{t-1}), or 0.0."""
        return self._returns[-1] if self._returns else 0.0

    def rolling_volatility(self) -> float:
        """Return sample standard deviation of log returns over the configured window."""
        if len(self._returns) < 2:
            return self.min_volatility
        arr = np.fromiter(self._returns, dtype=float)
        vol = float(np.std(arr, ddof=1))
        return max(self.min_volatility, vol)

    def short_term_volatility(self) -> float:
        """Return sample std dev over the shorter recent sub-window."""
        if len(self._returns) < 2:
            return self.min_volatility
        recent = list(self._returns)[-self.short_window :]
        if len(recent) < 2:
            return self.min_volatility
        vol = float(np.std(np.asarray(recent, dtype=float), ddof=1))
        return max(self.min_volatility, vol)

    def ewma_volatility(self) -> float:
        """Return exponentially weighted moving volatility."""
        if self._ewma_var is None:
            return self.min_volatility
        return max(self.min_volatility, math.sqrt(max(0.0, self._ewma_var)))

    def volatility_ratio(self) -> float:
        """Ratio of short-term volatility to baseline rolling volatility."""
        base = self.rolling_volatility()
        if base <= 1e-12:
            return 1.0
        return self.short_term_volatility() / base

    def cumulative_return(self, lookback: Optional[int] = None) -> float:
        """Sum of log returns over the last `lookback` observations."""
        if not self._returns:
            return 0.0
        n = lookback or self.short_window
        recent = list(self._returns)[-n:]
        return float(sum(recent))
