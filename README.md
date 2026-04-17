# ascos / tzarb

Timezone arbitrage detector for Polymarket.

Prediction markets price informed news 24/7, but liquidity isn't uniform
around the clock. When a catalyst lands during **ASIA** (00–08 UTC) or
**LATE_US** (21–24 UTC) the thin order book absorbs it slowly, and the
residual drift that continues into the next regional window is the
tradable edge. As more traders run 24/7 bots, that edge compresses —
this project quantifies both the edge and its rate of compression.

## Install

```
pip install -e ".[dev]"
```

## Usage

```
tzarb fetch --top 50 --interval 1m        # pull markets + 1-month history
tzarb scan  --min-jump 0.02 --zscore 3    # detect dislocations
tzarb compression --days 90               # is the edge still there?
```

Data lands in `.tzarb/data.db` (SQLite).

## How it works

1. **Zones** (`tzarb.zones`) — fixed UTC windows: ASIA, EU, US, LATE_US.
   Thin zones (ASIA, LATE_US) are the arbitrage hunting grounds.
2. **Detector** (`tzarb.detector`) — for each market, resample to bars,
   flag moves in thin zones that exceed both an absolute threshold and
   a z-score against a 7-day baseline, then measure directional
   follow-through in the next window.
3. **Compression** (`tzarb.compression`) — weekly medians of
   follow-through and settlement half-life, with OLS slope vs. time.
   Both slopes negative ⇒ edge is compressing.

Reference data pipeline: https://github.com/warproxxx/poly_data
