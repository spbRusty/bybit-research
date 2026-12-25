"""Статус 6 бумажных кошельков в ntfy (без L2 и лишних строк)."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notify import notify  # noqa: E402

STATES = [
    ("v1", "data/paper/scalp_shadow/state.json"),
    ("v2", "data/paper/scalp_shadow_v2/state.json"),
    ("v3", "data/paper/scalp_shadow_v3/state.json"),
    ("v4", "data/paper/scalp_shadow_v4/state.json"),
    ("v5", "data/paper/scalp_shadow_v5/state.json"),
    ("v6", "data/paper/scalp_shadow_v6/state.json"),
    ("v7", "data/paper/scalp_shadow_v7/state.json"),
    ("v8", "data/paper/scalp_shadow_v8/state.json"),
]


def main() -> int:
    lines = []
    for ver, rel in STATES:
        try:
            st = json.loads((ROOT / rel).read_text())
            lines.append(f"{ver}: ${st.get('balance', 0):.2f} · "
                         f"сделок {st.get('trade_count', 0)} · "
                         f"win {st.get('win_count', 0)}")
        except (OSError, ValueError):
            lines.append(f"{ver}: нет данных")
    now = datetime.now().strftime("%d.%m %H:%M")
    ok = notify(f"Кошельки {now}", "\n".join(lines), tags="bar_chart")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
