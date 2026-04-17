"""SQLite storage for markets, prices, and detected events.

Kept intentionally small: the detector recomputes from raw prices, so
storage only has to be durable enough that a scanner rerun is cheap.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    id          TEXT PRIMARY KEY,
    slug        TEXT,
    question    TEXT,
    yes_token   TEXT,
    volume      REAL,
    liquidity   REAL,
    end_date    INTEGER,
    closed      INTEGER,
    updated_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS prices (
    token_id TEXT NOT NULL,
    ts       INTEGER NOT NULL,
    p        REAL NOT NULL,
    PRIMARY KEY (token_id, ts)
);

CREATE INDEX IF NOT EXISTS idx_prices_token_ts ON prices(token_id, ts);

CREATE TABLE IF NOT EXISTS dislocations (
    market_id      TEXT NOT NULL,
    token_id       TEXT NOT NULL,
    zone           TEXT NOT NULL,
    event_ts       INTEGER NOT NULL,
    pre_price      REAL NOT NULL,
    event_price    REAL NOT NULL,
    followup_price REAL NOT NULL,
    jump           REAL NOT NULL,
    follow_through REAL NOT NULL,
    half_life_min  REAL,
    PRIMARY KEY (market_id, token_id, event_ts)
);
"""


@dataclass
class Store:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
        finally:
            conn.close()

    # ---- markets -----------------------------------------------------

    def upsert_markets(self, markets: Iterable) -> int:
        now = int(datetime.now(tz=timezone.utc).timestamp())
        rows = [
            (
                m.id,
                m.slug,
                m.question,
                m.yes_token,
                m.volume,
                m.liquidity,
                int(m.end_date.timestamp()) if m.end_date else None,
                int(m.closed),
                now,
            )
            for m in markets
        ]
        if not rows:
            return 0
        with self._conn() as c:
            c.executemany(
                """
                INSERT INTO markets (id, slug, question, yes_token, volume,
                                     liquidity, end_date, closed, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    slug=excluded.slug,
                    question=excluded.question,
                    yes_token=excluded.yes_token,
                    volume=excluded.volume,
                    liquidity=excluded.liquidity,
                    end_date=excluded.end_date,
                    closed=excluded.closed,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    # ---- prices ------------------------------------------------------

    def upsert_prices(self, token_id: str, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        payload = [
            (token_id, int(ts.timestamp()), float(p))
            for ts, p in zip(frame.index, frame["p"].to_numpy())
        ]
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO prices (token_id, ts, p) VALUES (?, ?, ?)",
                payload,
            )
        return len(payload)

    def load_prices(self, token_id: str) -> pd.DataFrame:
        with self._conn() as c:
            rows = c.execute(
                "SELECT ts, p FROM prices WHERE token_id=? ORDER BY ts", (token_id,)
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["p"], index=pd.DatetimeIndex([], tz="UTC", name="t"))
        ts = pd.to_datetime([r[0] for r in rows], unit="s", utc=True)
        return pd.DataFrame({"p": [r[1] for r in rows]}, index=pd.DatetimeIndex(ts, name="t"))

    # ---- dislocations ------------------------------------------------

    def upsert_dislocations(self, events: Iterable[dict]) -> int:
        payload = [
            (
                e["market_id"],
                e["token_id"],
                e["zone"],
                int(e["event_ts"].timestamp()) if isinstance(e["event_ts"], datetime) else int(e["event_ts"]),
                float(e["pre_price"]),
                float(e["event_price"]),
                float(e["followup_price"]),
                float(e["jump"]),
                float(e["follow_through"]),
                float(e["half_life_min"]) if e.get("half_life_min") is not None else None,
            )
            for e in events
        ]
        if not payload:
            return 0
        with self._conn() as c:
            c.executemany(
                """
                INSERT OR REPLACE INTO dislocations
                    (market_id, token_id, zone, event_ts,
                     pre_price, event_price, followup_price,
                     jump, follow_through, half_life_min)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
        return len(payload)

    def load_dislocations(
        self, *, since: datetime | None = None, zone: str | None = None
    ) -> pd.DataFrame:
        q = "SELECT * FROM dislocations WHERE 1=1"
        args: list = []
        if since is not None:
            q += " AND event_ts >= ?"
            args.append(int(since.timestamp()))
        if zone is not None:
            q += " AND zone = ?"
            args.append(zone)
        q += " ORDER BY event_ts"
        with self._conn() as c:
            df = pd.read_sql_query(q, c, params=args)
        if not df.empty:
            df["event_ts"] = pd.to_datetime(df["event_ts"], unit="s", utc=True)
        return df
