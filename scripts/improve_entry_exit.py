"""Бенчмарк вариантов входа/выхода на строгой модели (сигналы v6 за форвард)."""
from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import scalp_screen as SC  # noqa: E402
from src import execution_variants as EV  # noqa: E402
from src import strict_execution as SE  # noqa: E402
from src.instrument_info import get_instruments  # noqa: E402

CUT = 1798118155000
CONDITION = "(pl.col('tr_absorption_30s') gt 0.369415) & (pl.col('ob_spread_bps') gt 23.6015)"


def main() -> int:
    ev = SC.load_events()
    sub = SC.condition_mask(ev.filter(pl.col("ts_ms") > CUT), CONDITION).sort("ts_ms")
    ins = get_instruments()
    signals = []
    for r in sub.iter_rows(named=True):
        sym = r["symbol"]
        tick = float((ins.get(sym) or {}).get("tick_size") or 0.0)
        signals.append((sym, int(r["ts_ms"]), tick))
    print("сигналов v6 за форвард:", len(signals), flush=True)

    groups = defaultdict(list)
    for idx, (sym, ts, tick) in enumerate(signals):
        d0 = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        groups[(sym, d0)].append((idx, sym, ts, tick))

    variants = [
        ("база (0/0, 180с)", dict(horizon_sec=180)),
        ("выход +1 тик внутрь", dict(horizon_sec=180, exit_inside_ticks=1)),
        ("выход +2 тика внутрь", dict(horizon_sec=180, exit_inside_ticks=2)),
        ("выход по середине", dict(horizon_sec=180, exit_at_mid=True)),
        ("вход +1 тик внутрь", dict(horizon_sec=180, entry_inside_ticks=1)),
        ("вход+1 / выход+1", dict(horizon_sec=180, entry_inside_ticks=1, exit_inside_ticks=1)),
        ("выход+1 + ждать широкий спред", dict(horizon_sec=180, exit_inside_ticks=1,
                                             spread_aware_timeout=True, taker_max_spread_bps=40.0)),
        ("выход 0 + ждать широкий спред", dict(horizon_sec=180, spread_aware_timeout=True,
                                             taker_max_spread_bps=40.0)),
        ("выход+1, спред <= 40", dict(horizon_sec=180, exit_inside_ticks=1, max_spread_bps=40.0)),
        ("выход+1, спред <= 60", dict(horizon_sec=180, exit_inside_ticks=1, max_spread_bps=60.0)),
        ("выход+1, очередь/оборот <=1", dict(horizon_sec=180, exit_inside_ticks=1, max_queue_ratio=1.0)),
        ("выход+1, очередь/оборот <=2", dict(horizon_sec=180, exit_inside_ticks=1, max_queue_ratio=2.0)),
        ("выход+1, горизонт 30с", dict(horizon_sec=30, exit_inside_ticks=1)),
        ("выход+1, горизонт 60с", dict(horizon_sec=60, exit_inside_ticks=1)),
        ("выход+1, горизонт 300с", dict(horizon_sec=300, exit_inside_ticks=1)),
        ("выход+1, частичное исполн.", dict(horizon_sec=180, exit_inside_ticks=1, allow_partial=True)),
        ("выход+1, TP20/SL30", dict(horizon_sec=180, exit_inside_ticks=1,
                                   take_profit_bps=20.0, stop_loss_bps=30.0)),
        ("вход+1/выход+1 + ждать спред + <=60 + очередь<=2",
         dict(horizon_sec=180, entry_inside_ticks=1, exit_inside_ticks=1,
              spread_aware_timeout=True, taker_max_spread_bps=40.0,
              max_spread_bps=60.0, max_queue_ratio=2.0)),
    ]
    stats = {name: {"n": 0, "filled": 0, "maker": 0, "taker": 0, "stop": 0,
                    "nodata": 0, "rejected": 0, "nets": [], "pnl": 0.0,
                    "weights": []} for name, _ in variants}
    results = {}
    for gi, ((sym, ds), items) in enumerate(groups.items(), 1):
        d_next = (datetime.fromisoformat(ds).replace(tzinfo=timezone.utc)
                  + timedelta(days=1)).strftime("%Y-%m-%d")
        tr, ob = SE.load_market_slice(sym, [ds, d_next])
        for idx, sym_, ts, tick in items:
            n_for_signal = 0
            for name, kw in variants:
                r = EV.simulate_variant(sym_, ts, side="short", trades=tr, ob=ob,
                                        tick=tick, **kw)
                s = stats[name]
                s["n"] += 1
                if not r["entry_filled"]:
                    if r["reason"] in ("no_ob_at_entry", "no_ob_at_exit", "no_ob_at_force_exit"):
                        s["nodata"] += 1
                    else:
                        s["rejected"] += 1
                    continue
                s["filled"] += 1
                if r["net_bps"] is None:
                    s["nodata"] += 1
                    s["filled"] -= 1
                    continue
                mode = r["exit_mode"]
                if mode == "maker":
                    s["maker"] += 1
                elif mode == "taker_timeout":
                    s["taker"] += 1
                elif mode == "taker_stop":
                    s["stop"] += 1
                w = max(float(r.get("weight") or 1.0), 0.0)
                s["nets"].append(float(r["net_bps"]))
                s["weights"].append(w)
                s["pnl"] += ORDER_USD * float(r["net_bps"]) / 1e4 * w
        if gi % 40 == 0 or gi == len(groups):
            print(f"группы {gi}/{len(groups)}", flush=True)

    lines = []
    lines.append("УЛУЧШЕНИЕ ВХОДА/ВЫХОДА НА СТРОГОЙ МОДЕЛИ (сигналы v6, форвард с 24.12 16:15 МСК)")
    lines.append("Вход/выход: лимит на лучшем bid/ask или внутри спреда; очередь+объём; таймаут 15с; тейкер 7.5бп.")
    lines.append(f"Всего сигналов: {len(signals)}; размер $10; сумма PnL считается только по исполненным входам.")
    lines.append("")
    lines.append(f"{'Вариант':46s} {'вход':>5s} {'maker':>5s} {'taker':>5s} {'stop':>4s} {'mean':>8s} {'win%':>5s} {'PnL$':>7s}")
    for name, _ in variants:
        s = stats[name]
        nets = np.array(s["nets"]) if s["nets"] else np.array([0.0])
        w = np.array(s["weights"]) if s["weights"] else np.array([0.0])
        mean = float(np.average(nets, weights=w)) if w.sum() > 0 else float(nets.mean())
        win = float(np.mean(nets > 0) * 100) if len(nets) else 0.0
        lines.append(f"{name:46s} {s['filled']:5d} {s['maker']:5d} {s['taker']:5d} {s['stop']:4d} "
                     f"{mean:+8.2f} {win:5.1f} {s['pnl']:+7.2f}")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    path = ROOT / "docs" / "entry_exit_improvements_20261225.txt"
    path.write_text(text, encoding="utf-8")
    print("report:", path)
    return 0


ORDER_USD = 10.0

if __name__ == "__main__":
    sys.exit(main())
