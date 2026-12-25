"""Shadow-paper v6: v3 + v5 — широкий спред и сниженный порог впитывания."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v6"
FROZEN_AT_MS = 1798201350000  # 2026-12-24 16:15:55 МСК, старт форварда v6
CONDITION = ("(pl.col('tr_absorption_30s') gt 0.369415) & "
             "(pl.col('ob_spread_bps') gt 23.6015)")
EXTRA = {"filter": "tr_absorption_30s gt 0.369415 & ob_spread_bps gt 23.6015",
         "disc_net": 21.44, "val_net": 19.27, "oos_net": 18.87,
         "source": "анализ порогов 2026-12-24 (v3+v5)"}


def main() -> int:
    return run_paper("v6", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
