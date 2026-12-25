"""Отчёт: насколько меняется исполнение при честной модели очереди/объёма/таймаута."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strict_execution as SE  # noqa: E402

CUT = 1798118155000  # 2026-12-24 16:15:55 МСК — общий старт форварда
ORDER_USD = 10.0
STATES = [
    ("v1", ROOT / "data/paper/scalp_shadow/state.json"),
    ("v2", ROOT / "data/paper/scalp_shadow_v2/state.json"),
    ("v3", ROOT / "data/paper/scalp_shadow_v3/state.json"),
    ("v4", ROOT / "data/paper/scalp_shadow_v4/state.json"),
    ("v5", ROOT / "data/paper/scalp_shadow_v5/state.json"),
    ("v6", ROOT / "data/paper/scalp_shadow_v6/state.json"),
]
OLD30 = ROOT / "data/paper/scalp_shadow/state_bug_20261225.json"


def _ts_ms(t: dict) -> int:
    return int(datetime.fromisoformat(t["ts"]).timestamp() * 1000)


def main() -> int:
    groups: dict[str, list[dict]] = defaultdict(list)
    tasks = []  # (version, key, old_net_bps, old_pnl)
    for ver, path in STATES:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        for t in d.get("trades") or []:
            ts = _ts_ms(t)
            if ts <= CUT:
                continue
            side = t.get("side") or "short"
            h = int(t.get("horizon_sec") or 0)
            key = (t["symbol"], ts, h, side)
            groups[ver].append({"key": key, "net": float(t["net_bps"]),
                                "pnl": float(t["pnl_usd"])})
            tasks.append(key)
    # старое случайное правило 30с (253 сделки) — отдельной строкой
    old_trades = []
    if OLD30.exists():
        d = json.loads(OLD30.read_text())
        for t in d.get("trades") or []:
            if int(t.get("horizon_sec") or 0) != 30:
                continue
            ts = _ts_ms(t)
            key = (t["symbol"], ts, 30, t.get("side") or "short")
            old_trades.append({"key": key, "net": float(t["net_bps"]),
                               "pnl": float(t["pnl_usd"])})
            tasks.append(key)
    unique_keys = sorted(set(tasks), key=lambda k: (k[0], k[1], k[2], k[3]))
    print("уникальных сигналов для проверки:", len(unique_keys), flush=True)
    # группируем по (symbol, UTC-дата)
    by_sym_date = defaultdict(list)
    for k in unique_keys:
        sym, ts, h, side = k
        ds = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        by_sym_date[(sym, ds)].append(k)
    results = {}
    for gi, ((sym, ds), keys) in enumerate(by_sym_date.items(), 1):
        from datetime import timedelta
        d_next = (datetime.fromisoformat(ds).replace(tzinfo=timezone.utc)
                  + timedelta(days=1)).strftime("%Y-%m-%d")
        tr, ob = SE.load_market_slice(sym, [ds, d_next])
        for k in keys:
            _, ts, h, side = k
            results[k] = SE.simulate_trade(sym, ts, h, side, tr, ob, ORDER_USD)
        if gi % 30 == 0 or gi == len(by_sym_date):
            print(f"обработано групп {gi}/{len(by_sym_date)}", flush=True)

    def summarize(name: str, items: list[dict]) -> list[str]:
        n = len(items)
        if n == 0:
            return [f"{name:22s} n=0"]
        old_pnls = np.array([x["pnl"] for x in items])
        old_nets = np.array([x["net"] for x in items])
        strict_nets, strict_pnls = [], []
        unfilled = missing = maker = taker = 0
        for x in items:
            r = results[x["key"]]
            if not r["entry_filled"]:
                if r["reason"] in ("no_ob_at_entry",):
                    missing += 1
                else:
                    unfilled += 1
                continue
            if r["net_bps"] is None:
                missing += 1
                continue
            nb = float(r["net_bps"])
            strict_nets.append(nb)
            strict_pnls.append(ORDER_USD * nb / 1e4)
            if r["exit_mode"] == "maker":
                maker += 1
            else:
                taker += 1
        n_strict = len(strict_nets)
        line = (f"{name:22s} n={n:3d} | old: mean={old_nets.mean():+6.2f}бп pnl={old_pnls.sum():+.2f}$"
                f" | strict: filled={n_strict:3d} ({n_strict/n*100:4.0f}%)"
                f" unfilled={unfilled:3d} nostrictdata={missing:2d}"
                f" | exit maker={maker:3d} taker={taker:3d}")
        if n_strict:
            sn = np.array(strict_nets)
            line += (f" | strict mean={sn.mean():+6.2f}бп win={float((sn>0).mean()*100):4.0f}%"
                     f" pnl={sum(strict_pnls):+.2f}$")
        return [line]

    out = []
    out.append("ЧЕСТНАЯ ПРОВЕРКА ИСПОЛНЕНИЯ (очередь/объём на входе, лимитный выход или тейкер по таймауту)")
    out.append("Форвард с 24.12 16:15 МСК; размер сделки $10; сырые сделки + восстановленный стакан")
    out.append("")
    for ver, _ in STATES:
        out.extend(summarize(ver, groups.get(ver, [])))
    out.extend(summarize("старое правило 30с", old_trades))
    all_items = [x for v in groups.values() for x in v] + old_trades
    out.append("")
    out.extend(summarize("ИТОГО все", all_items))
    text = "\n".join(out) + "\n"
    print("\n" + text)
    path = ROOT / "docs" / "strict_execution_20261225.txt"
    path.write_text(text, encoding="utf-8")
    print("report:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
