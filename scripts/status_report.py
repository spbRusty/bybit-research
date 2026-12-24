"""Короткий статус раз в 3 часа в ntfy (вызывается в конце l2_search.service)."""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notify import notify  # noqa: E402


def main() -> int:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8420/api/overview", timeout=10) as r:
            ov = json.loads(r.read())
    except Exception:
        ov = {}
    svc = ov.get("services", {})
    act = sum(1 for v in svc.values() if v.get("active"))
    res = ov.get("research", {})
    paper = ov.get("paper", {})
    st = {}
    try:
        st = json.loads((ROOT / "data/paper_daily_trend/state.json").read_text())
    except (OSError, ValueError):
        pass
    pos = [s for s, q in (st.get("qty") or {}).items() if q and q > 0]
    def _scalp_state(rel: str) -> dict:
        try:
            return json.loads((ROOT / rel).read_text())
        except (OSError, ValueError):
            return {}
    scalp_states = [
        ("v1", _scalp_state("data/paper/scalp_shadow/state.json")),
        ("v2 +объём", _scalp_state("data/paper/scalp_shadow_v2/state.json")),
        ("v3 +спред", _scalp_state("data/paper/scalp_shadow_v3/state.json")),
        ("v4 +перекос", _scalp_state("data/paper/scalp_shadow_v4/state.json")),
        ("v5 порог ниже", _scalp_state("data/paper/scalp_shadow_v5/state.json")),
        ("v6 спред+порог", _scalp_state("data/paper/scalp_shadow_v6/state.json")),
    ]
    lines = [
        f"Сервисы: {act}/{len(svc)} активны",
        f"L2-вердикт: {res.get('verdict', '?')} · покрытие "
        f"{(res.get('coverage_ok_share') or 0):.1%} · OOS "
        f"{(res.get('n_events_oos') or 0) / 1e6:.1f}M событий",
        f"Бумага L2: {paper.get('status', '?')} "
        f"({paper.get('trade_count', 0)} сделок, ${paper.get('balance', 0):.0f})",
        f"Дневной тренд paper: ${st.get('equity', 1000):.2f} · "
        f"позиции: {', '.join(pos) if pos else 'вне рынка'}",
        *[(f"Скальп {name}: ${st.get('balance', 0):.2f} · сделок {st.get('trade_count', 0)} "
           f"· win {st.get('win_count', 0)}" if st else f"Скальп {name}: нет данных")
          for name, st in scalp_states],
        "Следующий сигнал: 03:15 МСК",
    ]
    now = datetime.now().strftime("%d.%m %H:%M")
    notify(f"Статус {now}", "\n".join(lines), tags="bar_chart")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
