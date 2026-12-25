"""Shadow-paper v1: ЗАМОРОЖЕННОЕ базовое правило (absorption + spread, short 180s).

Не зависит от текущего выбора скринера: правило закреплено навсегда
(архив archive/scalp_v1_20261224). Изоляция: data/paper/scalp_shadow/state.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA, RESULTS_DIR  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow"
FROZEN_AT_MS = 1798201350000  # 2026-12-24 16:15:55 МСК, старт общего форварда
CONDITION = ("(pl.col('tr_absorption_30s') gt 1.56595) & "
             "(pl.col('ob_spread_bps') gt 19.9667)")
EXTRA = {"source": "scalp_screen_20261224T122408Z.json (frozen v1)",
         "disc_net": 14.340065049641465,
         "val_net": 15.20105087643138,
         "oos_net": 15.171508866087683}


def main() -> int:
    return run_paper("v1", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
