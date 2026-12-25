"""Shadow-paper v5: v1 со сниженным порогом впитывания (80-й процентиль)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v5"
FROZEN_AT_MS = 1798201350000  # 2026-12-24 16:15:55 МСК, старт форварда v5
CONDITION = ("(pl.col('tr_absorption_30s') gt 0.369415) & "
             "(pl.col('ob_spread_bps') gt 19.9667)")
EXTRA = {"filter": "tr_absorption_30s gt 0.369415 (q80 discovery)",
         "disc_net": 14.29, "val_net": 15.60, "oos_net": 15.00,
         "source": "анализ порогов 2026-12-24 (discovery q80)"}


def main() -> int:
    return run_paper("v5", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
