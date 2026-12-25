"""Shadow-paper v4: широкий спред, шорт 180 секунд (замена убыточной v4 cvd).

Правило взято из скринера: ob_spread_bps > 20.3459, maker_maker short 180s
(горизонт 30с заменён на 180с по результатам строгой проверки исполнения).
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
FROZEN_AT_MS = 1798201350000  # 2026-12-25 12:24:25 МСК, старт нового форварда v4
CONDITION = "pl.col('ob_spread_bps') gt 20.3459"
EXTRA = {"filter": "ob_spread_bps gt 20.3459 (short 180s)",
         "disc_net": 10.78, "val_net": 7.32, "oos_net": 5.16,
         "source": "scalp_screen_20261225T092654Z.json; horizon=180s 25.12"}


def main() -> int:
    return run_paper("v4", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
