"""Инкрементальный сборщик событийных скальпинг-фич (5-сек сетка, 30с-5м).

ob_reconstructor хранит снапшоты ~3 дня, поэтому дневные партиции
data/events/scalp_events/{YYYY-MM-DD}.parquet накапливаются и НЕ перезаписываются
меньшим числом строк (атомарная запись через staging + manifest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA, MARKET_DATA_DIR  # noqa: E402
from src import scalp_features as SF  # noqa: E402

OB_ROOTS = (MARKET_DATA_DIR / "orderbook" / "reconstructed",
            DATA / "market" / "orderbook" / "reconstructed")
OUT_DIR = DATA / "events" / "scalp_events"
STAGE_DIR = DATA / "events" / "scalp_events.stage"
MANIFEST = DATA / "events" / "scalp_events_manifest.json"


def _load_manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text())
    except (OSError, ValueError):
        return {}


def _save_manifest(m: dict) -> None:
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, sort_keys=True))
    os.replace(tmp, MANIFEST)


def _ob_index() -> dict[str, dict[str, list[Path]]]:
    per: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for root in OB_ROOTS:
        if not root.is_dir():
            continue
        for sym_dir in root.iterdir():
            if not sym_dir.is_dir():
                continue
            for f in sym_dir.glob("*.parquet"):
                d = f.name[:10]
                if len(d) == 10 and d[4] == "-" and d[7] == "-":
                    per[d][sym_dir.name].append(f)
    return per


def _sig(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        st = f.stat()
        h.update(f"{f}:{st.st_size}:{int(st.st_mtime_ns)}".encode())
    return h.hexdigest()[:16]


def _read_ob(files: list[Path]) -> pl.DataFrame | None:
    try:
        df = pl.concat([pl.read_parquet(f) for f in sorted(files)], how="diagonal")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ob read failed {files[0].parent.name}: {e}", flush=True)
        return None
    return df


def _read_opt(path: Path, cols: list[str]) -> pl.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pl.read_parquet(path, columns=cols)
    except Exception:
        return None


def build_date(date: str, syms: list[str], ob_map: dict[str, list[Path]]) -> pl.DataFrame | None:
    frames = []
    ok_syms = 0
    t0 = time.time()
    for i, sym in enumerate(syms, 1):
        tr_path = MARKET_DATA_DIR / "trades" / "linear" / sym / f"{date}.parquet"
        if not tr_path.exists():
            continue
        try:
            tr = pl.read_parquet(tr_path, columns=["ts", "is_buy", "price", "size"])
        except Exception:
            continue
        if tr.height == 0:
            continue
        liq = _read_opt(MARKET_DATA_DIR / "liquidation" / "linear" / sym / f"{date}.parquet",
                        ["ts", "is_sell", "price", "size"])
        fut = _read_opt(MARKET_DATA_DIR / "futures" / "linear" / sym / f"{date}.parquet",
                        ["ts", "funding_rate", "mark_px", "index_px", "oi_value"])
        ob = _read_ob(ob_map[sym])
        try:
            ev = SF.build_symbol_day(sym, date, tr, liq, ob, fut)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {date} {sym}: {e}", flush=True)
            continue
        if ev is not None and ev.height:
            frames.append(ev)
            ok_syms += 1
            tot = sum(f.height for f in frames)
            if i % 50 == 0 or i == len(syms):
                print(f"{date}: {i}/{len(syms)} symbols, events={tot}, {time.time() - t0:.0f}s", flush=True)
    if not frames:
        return None
    return pl.concat(frames, how="diagonal_relaxed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=None)
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    idx = _ob_index()
    dates = sorted(a.dates) if a.dates else sorted(idx)
    manifest = _load_manifest()
    total = 0
    for date in dates:
        ob_map = idx.get(date, {})
        if not ob_map:
            continue
        sig = _sig([f for fs in ob_map.values() for f in fs])
        dest = OUT_DIR / f"{date}.parquet"
        if not a.force and manifest.get(date) == sig and dest.exists():
            print(f"{date}: unchanged — skip", flush=True)
            continue
        syms = sorted(ob_map)
        if a.max_symbols:
            syms = syms[:a.max_symbols]
        ev = build_date(date, syms, ob_map)
        if ev is None or ev.height == 0:
            print(f"{date}: no events", flush=True)
            continue
        # НЕ перезаписывать дату меньшим числом строк
        if dest.exists():
            try:
                old_n = pl.scan_parquet(dest).select(pl.len()).collect().item()
            except Exception:
                old_n = -1
            if ev.height < old_n:
                print(f"{date}: new {ev.height} < existing {old_n} — keep existing", flush=True)
                manifest[date] = sig
                continue
        ev = ev.sort("ts_ms")
        tmp = STAGE_DIR / f"{date}.parquet.tmp"
        ev.write_parquet(tmp)
        os.replace(tmp, dest)
        manifest[date] = sig
        _save_manifest(manifest)
        total += ev.height
        print(f"{date}: saved {ev.height} events ({ev['symbol'].n_unique()} symbols)", flush=True)
    print(f"done: total new events {total}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
