"""Classify UTC timestamps into regional trading windows.

Polymarket is a 24/7 market, but activity clusters around the waking
hours of the three main regions. These boundaries are chosen in UTC so
they're stable across DST transitions (Polymarket itself is UTC-native).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd

ASIA = "ASIA"
EU = "EU"
US = "US"
LATE_US = "LATE_US"

ZONE_ORDER = (ASIA, EU, US, LATE_US)
THIN_ZONES = frozenset({ASIA, LATE_US})


@dataclass(frozen=True)
class ZoneWindow:
    name: str
    start_hour: int  # inclusive, UTC
    end_hour: int    # exclusive, UTC

    def contains(self, hour: int) -> bool:
        if self.start_hour < self.end_hour:
            return self.start_hour <= hour < self.end_hour
        # wraps midnight
        return hour >= self.start_hour or hour < self.end_hour


ZONES: tuple[ZoneWindow, ...] = (
    ZoneWindow(ASIA, 0, 8),
    ZoneWindow(EU, 8, 13),
    ZoneWindow(US, 13, 21),
    ZoneWindow(LATE_US, 21, 24),
)


def classify(ts: datetime | pd.Timestamp) -> str:
    """Return the zone name for a timestamp (coerced to UTC)."""
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    hour = ts.hour
    for zone in ZONES:
        if zone.contains(hour):
            return zone.name
    raise ValueError(f"no zone for hour={hour}")  # unreachable


def classify_series(index: pd.DatetimeIndex) -> pd.Series:
    """Vectorized zone classification for a DatetimeIndex."""
    if index.tz is None:
        index = index.tz_localize("UTC")
    else:
        index = index.tz_convert("UTC")
    hours = index.hour.to_numpy()
    out = np.empty(len(hours), dtype=object)
    for zone in ZONES:
        if zone.start_hour < zone.end_hour:
            mask = (hours >= zone.start_hour) & (hours < zone.end_hour)
        else:
            mask = (hours >= zone.start_hour) | (hours < zone.end_hour)
        out[mask] = zone.name
    return pd.Series(out, index=index, name="zone")


def is_thin(zone: str) -> bool:
    return zone in THIN_ZONES


def zone_boundaries_utc(day: datetime) -> list[tuple[datetime, datetime, str]]:
    """Return [(start, end, zone)] for the UTC calendar day of `day`."""
    day = day.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    out: list[tuple[datetime, datetime, str]] = []
    for zone in ZONES:
        start = day.replace(hour=zone.start_hour)
        if zone.start_hour < zone.end_hour:
            end = day.replace(hour=zone.end_hour) if zone.end_hour < 24 else day + pd.Timedelta(days=1)
            end = end.to_pydatetime() if isinstance(end, pd.Timestamp) else end
        else:
            end = (day + pd.Timedelta(days=1)).to_pydatetime().replace(hour=zone.end_hour)
        out.append((start, end, zone.name))
    return out


def classify_iter(items: Iterable[datetime]) -> list[str]:
    return [classify(ts) for ts in items]
