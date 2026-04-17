import numpy as np
import pandas as pd

from tzarb import compression


def _events(weeks: int, ft_start: float, ft_end: float, hl_start: float, hl_end: float):
    rows = []
    for w in range(weeks):
        # 10 events per week, steadily compressing
        frac = w / max(1, weeks - 1)
        ft = ft_start + (ft_end - ft_start) * frac
        hl = hl_start + (hl_end - hl_start) * frac
        for i in range(10):
            ts = pd.Timestamp("2026-01-05", tz="UTC") + pd.Timedelta(weeks=w, hours=i)
            rows.append({
                "market_id": "m", "token_id": "t", "zone": "ASIA",
                "event_ts": ts,
                "pre_price": 0.5, "event_price": 0.55, "followup_price": 0.58,
                "jump": 0.05, "follow_through": ft, "half_life_min": hl,
            })
    return pd.DataFrame(rows)


def test_empty_events_returns_empty_report():
    report = compression.compute(pd.DataFrame(columns=["event_ts"]))
    assert report.weeks == 0
    assert np.isnan(report.follow_through_slope)


def test_compressing_edge_has_negative_slopes():
    events = _events(weeks=8, ft_start=0.08, ft_end=0.01, hl_start=120, hl_end=20)
    report = compression.compute(events)
    assert report.weeks >= 6
    assert report.follow_through_slope < 0
    assert report.half_life_slope < 0
    assert report.is_compressing()


def test_stable_edge_not_flagged():
    events = _events(weeks=6, ft_start=0.05, ft_end=0.05, hl_start=60, hl_end=60)
    report = compression.compute(events)
    assert not report.is_compressing()


def test_widening_edge_not_flagged():
    events = _events(weeks=6, ft_start=0.02, ft_end=0.08, hl_start=30, hl_end=90)
    report = compression.compute(events)
    assert report.follow_through_slope > 0
    assert report.half_life_slope > 0
    assert not report.is_compressing()
