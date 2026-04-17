import numpy as np
import pandas as pd

from tzarb.detector import DetectorConfig, detect


def _frame(values, start="2026-04-01T00:00:00Z", freq="15min"):
    idx = pd.date_range(start=start, periods=len(values), freq=freq, tz="UTC")
    return pd.DataFrame({"p": values}, index=idx)


def test_detect_returns_empty_with_insufficient_history():
    df = _frame([0.5, 0.5, 0.5])
    events = detect(df, market_id="m", token_id="t")
    assert events.empty


def test_detect_flags_thin_zone_jump_with_follow_through():
    # Baseline flat at 0.50 for 4 days, then a sharp jump in ASIA zone
    # (hour 04 UTC on day 5), followed by continued drift upward.
    base = [0.50] * (96 * 4)        # 4 days of 15-min bars, flat
    # Day 5 (2026-04-05 UTC): keep flat through 03:45 UTC (16 bars),
    # then jump at 04:00 UTC — an ASIA-zone dislocation.
    day5 = [0.50] * 16              # 00:00 .. 03:45 UTC
    jump = [0.55, 0.57, 0.58, 0.59] # 04:00 .. 04:45 UTC (event window)
    drift = [0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67,
             0.68, 0.69, 0.70, 0.71]  # continued upward
    values = base + day5 + jump + drift

    df = _frame(values)
    cfg = DetectorConfig(bar="15min", min_jump=0.02, zscore=2.0)
    events = detect(df, market_id="m1", token_id="tok", cfg=cfg)

    assert not events.empty
    first = events.iloc[0]
    assert first["zone"] == "ASIA"
    assert first["jump"] > 0.02
    assert first["follow_through"] > 0   # informed drift continued


def test_detect_ignores_quiet_thin_zones():
    # Small wiggles only — should not trigger.
    rng = np.random.default_rng(42)
    noise = 0.5 + rng.normal(scale=0.001, size=96 * 5)
    df = _frame(noise.tolist())
    events = detect(df, market_id="m", token_id="t")
    assert events.empty


def test_detect_skips_us_daytime_jumps():
    # Large jump but during US daytime — not a timezone arb event.
    base = [0.5] * (96 * 4)
    # Day 5 US zone starts at 13:00 UTC => 52nd bar
    day5 = [0.5] * 56   # 00:00..13:45
    spike = [0.55, 0.57, 0.60, 0.62]   # 14:00..14:45 US zone
    tail = [0.62] * 40
    df = _frame(base + day5 + spike + tail)
    cfg = DetectorConfig(bar="15min", min_jump=0.02, zscore=2.0)
    events = detect(df, market_id="m", token_id="t", cfg=cfg)
    assert events.empty or all(events["zone"].isin(["ASIA", "LATE_US"]))


def test_invalid_config_rejected():
    import pytest

    with pytest.raises(ValueError):
        DetectorConfig(bar="3min").validate()
    with pytest.raises(ValueError):
        DetectorConfig(min_jump=0).validate()
    with pytest.raises(ValueError):
        DetectorConfig(zscore=-1).validate()
