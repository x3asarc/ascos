import json

import httpx
import pandas as pd

from tzarb.polymarket import PolymarketClient, _history_to_frame, _parse_market


def _mock_transport(routes: dict[str, object]):
    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path
        payload = routes.get(key)
        if payload is None:
            return httpx.Response(404, json={})
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def test_parse_market_handles_stringified_token_ids():
    raw = {
        "id": "42",
        "slug": "foo",
        "question": "Will it?",
        "clobTokenIds": json.dumps(["yes-id", "no-id"]),
        "volume": "1500.5",
        "liquidity": "200",
        "endDate": "2026-12-31T00:00:00Z",
        "closed": False,
    }
    m = _parse_market(raw)
    assert m is not None
    assert m.token_ids == ("yes-id", "no-id")
    assert m.yes_token == "yes-id"
    assert m.volume == 1500.5


def test_history_to_frame_deduplicates():
    hist = [
        {"t": 1_700_000_000, "p": 0.5},
        {"t": 1_700_000_000, "p": 0.55},  # duplicate ts
        {"t": 1_700_003_600, "p": 0.6},
    ]
    df = _history_to_frame(hist)
    assert len(df) == 2
    assert df.iloc[0]["p"] == 0.55   # last-write-wins on duplicate
    assert df.iloc[1]["p"] == 0.6


def test_client_price_history_parses_response():
    transport = _mock_transport({
        "/prices-history": {"history": [{"t": 1_700_000_000, "p": 0.42}]},
    })
    http = httpx.Client(transport=transport, base_url="https://example")
    client = PolymarketClient(client=http)
    df = client.price_history("tok", interval="1d")
    assert len(df) == 1
    assert df.iloc[0]["p"] == 0.42


def test_client_list_markets_paginates():
    pages = {
        0: [{"id": "a", "slug": "a", "question": "A?", "clobTokenIds": "[\"t1\",\"t2\"]", "volume": 1_000_000}],
        1: [],
    }
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", 0))
        if request.url.path != "/markets":
            return httpx.Response(404)
        calls["count"] += 1
        page_idx = offset // 500
        return httpx.Response(200, json=pages.get(page_idx, []))

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = PolymarketClient(client=http)
    out = client.list_markets(limit=500, min_volume=0)
    assert len(out) == 1
    assert out[0].yes_token == "t1"
    assert calls["count"] == 1  # second page was empty, loop broke before fetching
