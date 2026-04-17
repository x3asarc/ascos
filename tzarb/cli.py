"""Command-line entry points for the timezone arbitrage scanner."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from . import compression as compression_mod
from .detector import DetectorConfig, detect
from .polymarket import PolymarketClient
from .storage import Store

app = typer.Typer(add_completion=False, help="Timezone arbitrage detector for Polymarket.")
console = Console()

DEFAULT_DB = Path(".tzarb/data.db")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def fetch(
    top: int = typer.Option(50, help="Top N markets by volume."),
    min_volume: float = typer.Option(100_000.0, help="Minimum market volume (USDC)."),
    interval: str = typer.Option("1w", help="CLOB history interval (1h,6h,1d,1w,1m,max)."),
    fidelity: int = typer.Option(60, help="Minutes per price point."),
    db: Path = typer.Option(DEFAULT_DB, help="SQLite database path."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fetch active markets and their price history into the local store."""
    _configure_logging(verbose)
    store = Store(path=db)

    with PolymarketClient() as client:
        markets = client.list_markets(active=True, closed=False, min_volume=min_volume)
        markets = sorted(markets, key=lambda m: m.volume, reverse=True)[:top]
        store.upsert_markets(markets)
        console.log(f"Saved {len(markets)} markets")

        for m in markets:
            if not m.yes_token:
                continue
            try:
                frame = client.price_history(m.yes_token, interval=interval, fidelity=fidelity)
            except Exception as exc:  # narrow http errors already retried inside client
                console.log(f"[yellow]skip {m.slug}: {exc}[/yellow]")
                continue
            if frame.empty:
                continue
            store.upsert_prices(m.yes_token, frame)
            console.log(f"{m.slug:40.40s}  points={len(frame):5d}")


@app.command()
def scan(
    db: Path = typer.Option(DEFAULT_DB, help="SQLite database path."),
    min_jump: float = typer.Option(0.02, help="Minimum probability jump."),
    zscore: float = typer.Option(3.0, help="Z-score threshold for jumps."),
    bar: str = typer.Option("15min", help="Resampling bar width."),
    top: int = typer.Option(20, help="Rows to display."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Detect dislocations on stored prices and persist them."""
    _configure_logging(verbose)
    store = Store(path=db)
    cfg = DetectorConfig(bar=bar, min_jump=min_jump, zscore=zscore)

    markets = _load_markets(store)
    all_events: list[pd.DataFrame] = []
    for m in markets:
        if not m["yes_token"]:
            continue
        prices = store.load_prices(m["yes_token"])
        events = detect(prices, market_id=m["id"], token_id=m["yes_token"], cfg=cfg)
        if events.empty:
            continue
        events["question"] = m["question"]
        store.upsert_dislocations(events.to_dict("records"))
        all_events.append(events)

    if not all_events:
        console.print("[yellow]no dislocations found[/yellow]")
        raise typer.Exit(code=0)

    frame = pd.concat(all_events, ignore_index=True)
    frame = frame.sort_values("follow_through", ascending=False)
    _render_events(frame.head(top))


@app.command()
def compression(
    db: Path = typer.Option(DEFAULT_DB, help="SQLite database path."),
    days: int = typer.Option(90, help="Lookback window in days."),
) -> None:
    """Report whether the timezone edge is compressing."""
    store = Store(path=db)
    since = datetime.now(tz=timezone.utc) - timedelta(days=days)
    events = store.load_dislocations(since=since)
    report = compression_mod.compute(events)
    console.print(f"[bold]edge compression[/bold] — {report.summary()}")
    console.print(
        f"  follow-through latest: {report.follow_through_latest:+.4f}\n"
        f"  half-life latest:      {report.half_life_latest:.1f} min\n"
        f"  weeks observed:        {report.weeks}"
    )


def _load_markets(store: Store) -> list[dict]:
    with store._conn() as c:  # intentional: small internal helper
        rows = c.execute(
            "SELECT id, slug, question, yes_token FROM markets WHERE closed=0"
        ).fetchall()
    return [
        {"id": r[0], "slug": r[1], "question": r[2], "yes_token": r[3]} for r in rows
    ]


def _render_events(frame: pd.DataFrame) -> None:
    table = Table(title="Top timezone-arbitrage dislocations (by follow-through)")
    table.add_column("when (UTC)")
    table.add_column("zone")
    table.add_column("market")
    table.add_column("jump", justify="right")
    table.add_column("follow", justify="right")
    table.add_column("half-life", justify="right")

    for _, row in frame.iterrows():
        ts = pd.to_datetime(row["event_ts"], utc=True).strftime("%Y-%m-%d %H:%M")
        q = (row.get("question") or "")[:50]
        hl = row.get("half_life_min")
        hl_str = f"{hl:.0f}m" if pd.notna(hl) else "—"
        table.add_row(
            ts,
            str(row["zone"]),
            q,
            f"{row['jump']:+.3f}",
            f"{row['follow_through']:+.3f}",
            hl_str,
        )
    console.print(table)


if __name__ == "__main__":
    app()
