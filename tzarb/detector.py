"""Detect timezone-arbitrage dislocations from Polymarket price history.

A *dislocation* here is a price jump that occurs in a thin-liquidity
zone (ASIA or LATE_US) and is followed by continued drift in the same
direction during the next zone. That follow-through is the tradable
edge: it means the initial move carried real information but was not
fully priced because the market was understaffed.

Inputs:
    prices: DataFrame with a UTC DatetimeIndex and a single column ``p``
            containing the implied probability (0-1).

Outputs:
    DataFrame of events with pre/event/followup prices, jump magnitude,
    directional follow-through, and estimated settlement half-life.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Iterator

import numpy as np
import pandas as pd

from .zones import classify_series, is_thin


@dataclass(frozen=True)
class DetectorConfig:
    """Parameters controlling sensitivity of the detector.

    The defaults are tuned for Polymarket hourly data where a single
    0.03 probability jump is already meaningful for liquid markets.
    """

    bar: str = "15min"
    event_window: str = "45min"       # width of a dislocation event
    followup_window: str = "3h"        # look-forward for confirmation
    min_jump: float = 0.02             # minimum |Δprob| to count as a jump
    zscore: float = 3.0                # jump must exceed this z against baseline
    baseline_window: str = "7D"        # lookback for baseline volatility
    min_history: str = "3D"            # skip markets with less data

    _allowed_bars: tuple[str, ...] = field(
        default=("5min", "10min", "15min", "30min", "1h"), repr=False
    )

    def validate(self) -> None:
        if self.bar not in self._allowed_bars:
            raise ValueError(f"bar={self.bar!r} not in {self._allowed_bars}")
        if self.min_jump <= 0:
            raise ValueError("min_jump must be positive")
        if self.zscore <= 0:
            raise ValueError("zscore must be positive")


def _resample(prices: pd.DataFrame, cfg: DetectorConfig) -> pd.DataFrame:
    if prices.empty:
        return prices
    out = prices["p"].resample(cfg.bar).last().ffill().to_frame()
    out.index.name = "t"
    return out


def _baseline_sigma(returns: pd.Series, cfg: DetectorConfig) -> pd.Series:
    """Rolling std of bar-to-bar returns. Used as the jump threshold."""
    return returns.rolling(cfg.baseline_window, min_periods=8).std(ddof=0)


def _half_life(series: pd.Series, target: float) -> float | None:
    """Minutes from first sample until |series - target| halves from its start.

    Returns None if the series never closes half the gap within its span.
    """
    if series.empty:
        return None
    start_gap = abs(series.iloc[0] - target)
    if start_gap == 0:
        return 0.0
    threshold = start_gap / 2.0
    diffs = (series - target).abs()
    hits = diffs.index[diffs <= threshold]
    if len(hits) == 0:
        return None
    delta = hits[0] - series.index[0]
    return delta.total_seconds() / 60.0


def detect(
    prices: pd.DataFrame,
    *,
    market_id: str,
    token_id: str,
    cfg: DetectorConfig | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of dislocation events for one token's prices."""
    cfg = cfg or DetectorConfig()
    cfg.validate()

    if prices.empty or len(prices) < 2:
        return _empty_events()
    span = prices.index.max() - prices.index.min()
    if span < pd.Timedelta(cfg.min_history):
        return _empty_events()

    bars = _resample(prices, cfg)
    if len(bars) < 8:
        return _empty_events()

    event_bars = max(1, int(pd.Timedelta(cfg.event_window) / pd.Timedelta(cfg.bar)))
    followup_delta = pd.Timedelta(cfg.followup_window)

    # Δp across an event window; indexed by the window *end* bar
    jumps = bars["p"].diff(event_bars)
    bar_returns = bars["p"].diff()
    sigma = _baseline_sigma(bar_returns, cfg) * np.sqrt(event_bars)
    zones = classify_series(bars.index)

    events = _scan(
        bars=bars,
        jumps=jumps,
        sigma=sigma,
        zones=zones,
        cfg=cfg,
        event_bars=event_bars,
        followup_delta=followup_delta,
        market_id=market_id,
        token_id=token_id,
    )
    return pd.DataFrame(list(events), columns=_event_columns())


def _scan(
    *,
    bars: pd.DataFrame,
    jumps: pd.Series,
    sigma: pd.Series,
    zones: pd.Series,
    cfg: DetectorConfig,
    event_bars: int,
    followup_delta: pd.Timedelta,
    market_id: str,
    token_id: str,
) -> Iterator[dict]:
    last_event_ts: pd.Timestamp | None = None
    cooldown = followup_delta  # avoid overlapping detections

    for i, ts in enumerate(bars.index):
        if i < event_bars:
            continue
        zone = zones.iloc[i]
        if not is_thin(zone):
            continue
        jump = jumps.iloc[i]
        if not np.isfinite(jump) or abs(jump) < cfg.min_jump:
            continue
        threshold = sigma.iloc[i]
        if np.isfinite(threshold) and threshold > 0 and abs(jump) < cfg.zscore * threshold:
            continue
        if last_event_ts is not None and ts - last_event_ts < cooldown:
            continue

        pre_ts = bars.index[i - event_bars]
        pre_price = float(bars["p"].iloc[i - event_bars])
        event_price = float(bars["p"].iloc[i])
        followup_end = ts + followup_delta
        followup_slice = bars.loc[ts:followup_end, "p"]
        if followup_slice.empty:
            continue
        followup_price = float(followup_slice.iloc[-1])
        direction = np.sign(jump)
        follow_through = float(direction * (followup_price - event_price))
        half_life = _half_life(followup_slice, followup_price)

        last_event_ts = ts
        yield {
            "market_id": market_id,
            "token_id": token_id,
            "zone": zone,
            "event_ts": ts,
            "pre_ts": pre_ts,
            "pre_price": pre_price,
            "event_price": event_price,
            "followup_price": followup_price,
            "jump": float(jump),
            "follow_through": follow_through,
            "half_life_min": half_life,
        }


def _event_columns() -> list[str]:
    return [
        "market_id", "token_id", "zone",
        "event_ts", "pre_ts",
        "pre_price", "event_price", "followup_price",
        "jump", "follow_through", "half_life_min",
    ]


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=_event_columns())
