from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tzarb.polymarket import Market
from tzarb.storage import Store


def test_roundtrip_markets_and_prices(tmp_path: Path):
    store = Store(path=tmp_path / "x.db")
    markets = [
        Market(
            id="m1", slug="slug-1", question="Will X happen?",
            token_ids=("tok-yes", "tok-no"), volume=1000.0, liquidity=500.0,
            end_date=datetime(2026, 12, 31, tzinfo=timezone.utc), closed=False,
        )
    ]
    assert store.upsert_markets(markets) == 1

    idx = pd.date_range("2026-04-01", periods=4, freq="1h", tz="UTC")
    frame = pd.DataFrame({"p": [0.5, 0.52, 0.51, 0.53]}, index=idx)
    assert store.upsert_prices("tok-yes", frame) == 4

    got = store.load_prices("tok-yes")
    assert len(got) == 4
    assert list(got["p"]) == [0.5, 0.52, 0.51, 0.53]


def test_upsert_is_idempotent(tmp_path: Path):
    store = Store(path=tmp_path / "x.db")
    idx = pd.date_range("2026-04-01", periods=3, freq="1h", tz="UTC")
    frame = pd.DataFrame({"p": [0.1, 0.2, 0.3]}, index=idx)
    store.upsert_prices("t", frame)
    store.upsert_prices("t", frame)
    got = store.load_prices("t")
    assert len(got) == 3


def test_dislocations_roundtrip(tmp_path: Path):
    store = Store(path=tmp_path / "x.db")
    events = [{
        "market_id": "m1", "token_id": "t1", "zone": "ASIA",
        "event_ts": datetime(2026, 4, 10, 5, 0, tzinfo=timezone.utc),
        "pre_price": 0.50, "event_price": 0.55, "followup_price": 0.58,
        "jump": 0.05, "follow_through": 0.03, "half_life_min": 45.0,
    }]
    assert store.upsert_dislocations(events) == 1
    df = store.load_dislocations(zone="ASIA")
    assert len(df) == 1
    assert df.iloc[0]["jump"] == 0.05
