"""Добавить состояния рынка (накопление/импульс/…) к scalp_events по 1m свечам."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA, RAW_KLINES_DIR  # noqa: E402
from src.market_states import STATE_COLS, compute_minute_states  # noqa: E402

EV_DIR = DATA / "events" / "scalp_events"
FEAT_DIR = DATA / "features"
STATES_CACHE = FEAT_DIR / "market_states.parquet"


def _needed_dates() -> list[str]:
    return sorted({p.name[:10] for p in EV_DIR.glob("*.parquet")})


def build_states(dates: list[str]) -> pl.DataFrame:
    months = sorted({d[:7] for d in dates})
    need = set(dates)
    # нужен предыдущий день для 24ч-окон
    need_ext = set()
    for d in dates:
        need_ext.add(d)
        prev = pl.date(int(d[:4]), int(d[5:7]), int(d[8:10])) - pl.duration(days=1)
        need_ext.add(str(prev))
    syms = set()
    for f in EV_DIR.glob("*.parquet"):
        pass
    syms = sorted({s for f in EV_DIR.glob("*.parquet")
                   for s in pl.scan_parquet(f).select("symbol").unique().collect()["symbol"].to_list()})
    frames = []
    for sym in syms:
        parts = []
        for m in months:
            fp = RAW_KLINES_DIR / "linear" / sym / f"{m}.parquet"
            if not fp.exists():
                continue
            d = (pl.read_parquet(fp, columns=["open_time", "high", "low", "close", "turnover"])
                 .sort("open_time").filter(pl.col("open_time").dt.strftime("%Y-%m-%d").is_in(list(need_ext))))
            if d.height:
                parts.append(d)
        if not parts:
            continue
        full = pl.concat(parts).sort("open_time")
        st = compute_minute_states(full)
        st = st.with_columns(pl.lit(sym).alias("symbol"))
        st = st.filter(pl.col("open_time").dt.strftime("%Y-%m-%d").is_in(list(need)))
        frames.append(st.select(["symbol", "open_time"] + STATE_COLS))
    return pl.concat(frames) if frames else pl.DataFrame()


def main() -> int:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    dates = _needed_dates()
    if not dates:
        print("no scalp_events"); return 0
    states = build_states(dates)
    print("states", states.height, "symbols", states["symbol"].n_unique(), "dates", dates, flush=True)
    states.write_parquet(STATES_CACHE)
    # join к партициям (идемпотентно)
    states = states.with_columns((pl.col("open_time").dt.epoch("ms") // 60000 * 60000).alias("min_ms"))
    for f in sorted(EV_DIR.glob("*.parquet")):
        ev = pl.read_parquet(f)
        if all(c in ev.columns for c in STATE_COLS):
            continue
        ev = ev.with_columns((pl.col("ts_ms") // 60000 * 60000).alias("min_ms"))
        # drop potential old state cols
        ev = ev.drop([c for c in STATE_COLS + ["min_ms"] if c in ev.columns], strict=False)
        ev = ev.with_columns((pl.col("ts_ms") // 60000 * 60000).alias("min_ms"))
        j = ev.join(states.select(["symbol", "min_ms"] + STATE_COLS), on=["symbol", "min_ms"], how="left")
        j = j.drop("min_ms")
        j = j.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in STATE_COLS[:6]])
        assert j.height == ev.height
        tmp = f.with_suffix(".parquet.tmp")
        j.write_parquet(tmp); os.replace(tmp, f)
        print(f"{f.name}: +states ({j.height} rows)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
