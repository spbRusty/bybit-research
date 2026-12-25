"""Shadow-paper v4: широкий спред, шорт 30 секунд (замена убыточной v4 cvd).

Правило взято из скринера: ob_spread_bps > 20.3459, maker_maker short 30s.
Старая версия v4 (фильтр tr_cvd_30s > 0) заархивирована в
archive/scalp_v4_cvd_20261225 и остановлена.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v4"
FROZEN_AT_MS = 1798190665000  # 2026-12-25 12:24:25 МСК, старт нового форварда v4
CONDITION = "pl.col('ob_spread_bps') gt 20.3459"
EXTRA = {"filter": "ob_spread_bps gt 20.3459 (short 30s)",
         "disc_net": 10.76, "val_net": 9.76, "oos_net": 9.35,
         "source": "scalp_screen_20261225T092654Z.json; заменяет v4 cvd 25.12"}


def main() -> int:
    return run_paper("v4", STATE_DIR, CONDITION, "maker_maker", "short", 30,
                     "net_maker_maker_short_30s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
