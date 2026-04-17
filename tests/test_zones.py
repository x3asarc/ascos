from datetime import datetime, timezone

import pandas as pd

from tzarb import zones


def test_classify_boundary_hours():
    assert zones.classify(datetime(2026, 4, 17, 0, 0, tzinfo=timezone.utc)) == zones.ASIA
    assert zones.classify(datetime(2026, 4, 17, 7, 59, tzinfo=timezone.utc)) == zones.ASIA
    assert zones.classify(datetime(2026, 4, 17, 8, 0, tzinfo=timezone.utc)) == zones.EU
    assert zones.classify(datetime(2026, 4, 17, 12, 59, tzinfo=timezone.utc)) == zones.EU
    assert zones.classify(datetime(2026, 4, 17, 13, 0, tzinfo=timezone.utc)) == zones.US
    assert zones.classify(datetime(2026, 4, 17, 20, 59, tzinfo=timezone.utc)) == zones.US
    assert zones.classify(datetime(2026, 4, 17, 21, 0, tzinfo=timezone.utc)) == zones.LATE_US
    assert zones.classify(datetime(2026, 4, 17, 23, 59, tzinfo=timezone.utc)) == zones.LATE_US


def test_classify_naive_timestamps_assumed_utc():
    naive = datetime(2026, 4, 17, 5, 0)
    assert zones.classify(naive) == zones.ASIA


def test_classify_non_utc_converted():
    # 09:00 America/New_York on 2026-04-17 == 13:00 UTC => US zone
    ts = datetime(2026, 4, 17, 9, 0, tzinfo=timezone.utc).astimezone(
        timezone.utc
    )
    # Simulate a non-UTC timezone via offset
    from datetime import timedelta

    eastern = timezone(timedelta(hours=-4))
    local = datetime(2026, 4, 17, 9, 0, tzinfo=eastern)
    assert zones.classify(local) == zones.US


def test_classify_series_matches_scalar():
    idx = pd.date_range("2026-04-17", periods=24, freq="1h", tz="UTC")
    series = zones.classify_series(idx)
    for ts, z in zip(idx, series):
        assert zones.classify(ts) == z


def test_is_thin():
    assert zones.is_thin(zones.ASIA)
    assert zones.is_thin(zones.LATE_US)
    assert not zones.is_thin(zones.US)
    assert not zones.is_thin(zones.EU)
