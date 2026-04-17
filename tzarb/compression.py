"""Measure whether the timezone edge is compressing over time.

We track two rolling metrics on the dislocation history:

  * **follow-through**: directional drift after a dislocation. As the
    edge compresses, follow-through shrinks toward zero — more traders
    are pricing the news in real time, leaving less residual drift.

  * **half-life**: minutes for half of the remaining gap between the
    event price and the post-event resting price to close. A shrinking
    half-life means dislocations correct faster.

A simple linear regression of each weekly metric against week index
gives us a compression slope. A negative, statistically separated slope
is evidence the edge is closing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CompressionReport:
    weeks: int
    follow_through_slope: float
    follow_through_latest: float
    half_life_slope: float
    half_life_latest: float
    sample_size: int

    def is_compressing(self) -> bool:
        # We say edge is compressing if both metrics trend down.
        return self.follow_through_slope < 0 and self.half_life_slope < 0

    def summary(self) -> str:
        direction = "compressing" if self.is_compressing() else "stable/widening"
        return (
            f"{direction}: Δfollow-through/week = {self.follow_through_slope:+.4f}, "
            f"Δhalf-life/week = {self.half_life_slope:+.2f}min, "
            f"samples={self.sample_size}"
        )


def weekly_metrics(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate events into weekly median follow-through and half-life."""
    if events.empty:
        return pd.DataFrame(columns=["follow_through", "half_life_min", "n"])
    df = events.copy()
    df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True)
    df = df.set_index("event_ts").sort_index()
    # Use signed follow-through magnitude — the informed direction is
    # already folded into the sign of `follow_through`, so the median of
    # absolute values captures "how much residual drift remains".
    df["ft_abs"] = df["follow_through"].abs()
    weekly = df.resample("W").agg(
        follow_through=("ft_abs", "median"),
        half_life_min=("half_life_min", "median"),
        n=("jump", "size"),
    )
    return weekly.dropna(how="all")


def _slope(series: pd.Series) -> float:
    """OLS slope against integer week index; NaN-safe."""
    y = series.to_numpy(dtype=float)
    mask = np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    x = np.arange(len(y), dtype=float)[mask]
    y = y[mask]
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return float("nan")
    return float(((x - x_mean) * (y - y_mean)).sum() / denom)


def compute(events: pd.DataFrame) -> CompressionReport:
    weekly = weekly_metrics(events)
    if weekly.empty:
        return CompressionReport(0, float("nan"), float("nan"), float("nan"), float("nan"), 0)

    ft_slope = _slope(weekly["follow_through"])
    hl_slope = _slope(weekly["half_life_min"])
    ft_latest = float(weekly["follow_through"].dropna().iloc[-1]) if weekly["follow_through"].notna().any() else float("nan")
    hl_latest = float(weekly["half_life_min"].dropna().iloc[-1]) if weekly["half_life_min"].notna().any() else float("nan")

    return CompressionReport(
        weeks=len(weekly),
        follow_through_slope=ft_slope,
        follow_through_latest=ft_latest,
        half_life_slope=hl_slope,
        half_life_latest=hl_latest,
        sample_size=int(weekly["n"].sum()),
    )
