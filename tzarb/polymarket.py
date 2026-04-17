"""Thin Polymarket API client for markets and price history.

Polymarket exposes two public HTTP surfaces used here:
  - Gamma API   (https://gamma-api.polymarket.com) for market metadata
  - CLOB API    (https://clob.polymarket.com)      for price history

We avoid authenticated endpoints on purpose: the detector only needs
public tick data.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

import httpx
import pandas as pd

log = logging.getLogger(__name__)

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"

DEFAULT_TIMEOUT = 20.0
DEFAULT_RETRIES = 4


@dataclass(frozen=True)
class Market:
    """Minimal market descriptor.

    `token_ids` are the yes/no CLOB token IDs needed for price-history
    queries; an empty tuple means the market isn't priced through CLOB
    (rare but possible for archived markets).
    """

    id: str
    slug: str
    question: str
    token_ids: tuple[str, ...]
    volume: float
    liquidity: float
    end_date: datetime | None
    closed: bool

    @property
    def yes_token(self) -> str | None:
        return self.token_ids[0] if self.token_ids else None


class PolymarketClient:
    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
    ) -> None:
        self._client = client or httpx.Client(timeout=timeout, follow_redirects=True)
        self._retries = retries
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "PolymarketClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        attempt = 0
        while True:
            try:
                r = self._client.get(url, params=params)
                if r.status_code == 429 or 500 <= r.status_code < 600:
                    raise httpx.HTTPStatusError(
                        "retryable", request=r.request, response=r
                    )
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, httpx.TransportError) as exc:
                attempt += 1
                if attempt > self._retries:
                    raise
                delay = min(2 ** attempt, 16)
                log.warning("GET %s failed (%s); retry %d in %ds", url, exc, attempt, delay)
                time.sleep(delay)

    # ---- markets -----------------------------------------------------

    def list_markets(
        self,
        *,
        active: bool = True,
        closed: bool = False,
        limit: int = 500,
        min_volume: float = 0.0,
        max_pages: int = 20,
    ) -> list[Market]:
        """Page through Gamma markets, filtering by liquidity."""
        out: list[Market] = []
        offset = 0
        for _ in range(max_pages):
            params = {
                "active": str(active).lower(),
                "closed": str(closed).lower(),
                "limit": limit,
                "offset": offset,
                "order": "volume",
                "ascending": "false",
            }
            payload = self._get(f"{GAMMA_BASE}/markets", params=params)
            if not payload:
                break
            for raw in payload:
                market = _parse_market(raw)
                if market is None:
                    continue
                if market.volume < min_volume:
                    continue
                out.append(market)
            if len(payload) < limit:
                break
            offset += limit
        return out

    # ---- prices ------------------------------------------------------

    def price_history(
        self,
        token_id: str,
        *,
        interval: str = "1h",
        fidelity: int = 60,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame indexed by UTC timestamp with column `p`.

        `fidelity` is minutes between points. The CLOB accepts either an
        `interval` shorthand (1h, 6h, 1d, 1w, 1m, max) or explicit
        `startTs`/`endTs` unix seconds.
        """
        params: dict[str, Any] = {"market": token_id, "fidelity": fidelity}
        if start_ts is not None or end_ts is not None:
            if start_ts is not None:
                params["startTs"] = start_ts
            if end_ts is not None:
                params["endTs"] = end_ts
        else:
            params["interval"] = interval
        payload = self._get(f"{CLOB_BASE}/prices-history", params=params)
        history = payload.get("history", []) if isinstance(payload, dict) else []
        return _history_to_frame(history)


def _parse_market(raw: dict[str, Any]) -> Market | None:
    try:
        token_ids_raw = raw.get("clobTokenIds") or "[]"
        if isinstance(token_ids_raw, str):
            import json

            token_ids = tuple(json.loads(token_ids_raw))
        else:
            token_ids = tuple(token_ids_raw)
        end_date = _parse_date(raw.get("endDate"))
        return Market(
            id=str(raw.get("id") or raw.get("conditionId") or ""),
            slug=str(raw.get("slug") or ""),
            question=str(raw.get("question") or ""),
            token_ids=token_ids,
            volume=float(raw.get("volume") or 0.0),
            liquidity=float(raw.get("liquidity") or 0.0),
            end_date=end_date,
            closed=bool(raw.get("closed")),
        )
    except (ValueError, TypeError) as exc:
        log.debug("skipping malformed market row: %s", exc)
        return None


def _parse_date(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _history_to_frame(history: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = [(int(pt["t"]), float(pt["p"])) for pt in history if "t" in pt and "p" in pt]
    if not rows:
        return pd.DataFrame(columns=["p"], index=pd.DatetimeIndex([], tz="UTC", name="t"))
    ts = pd.to_datetime([r[0] for r in rows], unit="s", utc=True)
    df = pd.DataFrame({"p": [r[1] for r in rows]}, index=pd.DatetimeIndex(ts, name="t"))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df
