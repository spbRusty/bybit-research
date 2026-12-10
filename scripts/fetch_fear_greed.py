"""История Crypto Fear & Greed (alternative.me) -> data/external/fear_greed.csv.

API отдаёт последние N дней и медленно на больших N: по умолчанию 200.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "fear_greed.csv"
URL = "https://api.alternative.me/fng/?limit={limit}&format=json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=240)
    a = ap.parse_args()
    with tempfile.NamedTemporaryFile(suffix=".json") as tf:
        r = subprocess.run(["curl", "-sS", "--max-time", str(a.timeout),
                            URL.format(limit=a.limit), "-o", tf.name], timeout=a.timeout + 20)
        if r.returncode != 0:
            print("curl failed", r.returncode, file=sys.stderr)
            return 1
        data = json.load(open(tf.name))["data"]
    rows = sorted(
        (dt.datetime.fromtimestamp(int(x["timestamp"]), dt.timezone.utc).strftime("%Y-%m-%d"),
         int(x["value"]), x["value_classification"]) for x in data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "value", "classification"])
        w.writerows(rows)
    print(f"saved {len(rows)} rows -> {OUT} ({rows[0][0]}..{rows[-1][0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
