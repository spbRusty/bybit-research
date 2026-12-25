"""FastAPI dashboard server. Read-only API over existing pipeline artifacts.

Usage: python -m src.dashboard.server
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, Query, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config.settings import ROOT
from src.dashboard import collectors

app = FastAPI(title="Bybit Research Dashboard", version="0.2.0")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/scalp-papers")
def api_scalp_papers():
    papers = []
    x_min = None
    x_max = int(time.time() * 1000)
    for name, sub in (("v1", "scalp_shadow"), ("v2", "scalp_shadow_v2"),
                      ("v3", "scalp_shadow_v3"), ("v4", "scalp_shadow_v4"),
                      ("v5", "scalp_shadow_v5"), ("v6", "scalp_shadow_v6"),
                      ("v7", "scalp_shadow_v7"), ("v8", "scalp_shadow_v8")):
        state_file = ROOT / "data" / "paper" / sub / "state.json"
        try:
            st = json.loads(state_file.read_text())
        except (OSError, ValueError):
            st = {}
        trades = st.get("trades") or []
        balance = float(st.get("balance") or 200.0)
        parsed = []
        for t in trades:
            try:
                ts_ms = int(datetime.fromisoformat(t["ts"]).timestamp() * 1000)
            except (ValueError, KeyError, TypeError):
                continue
            parsed.append((ts_ms, t))
        parsed.sort(key=lambda x: x[0])
        total_trades = int(st.get("trade_count") or len(parsed))
        start_ts = int(st.get("start_ts") or 0)
        if total_trades > len(parsed) and parsed:
            # история обрезана до 500 сделок: начинаем с первой сохранённой
            start_ts = parsed[0][0]
        elif not start_ts:
            start_ts = parsed[0][0] if parsed else x_max
        pnls = [float(t.get("pnl_usd") or 0.0) for _, t in parsed]
        bal = balance - sum(pnls)
        pts = [[start_ts, round(bal, 4), "", ""]]
        for (ts_ms, tr), pnl in zip(parsed, pnls):
            bal += pnl
            sym = str(tr.get("symbol") or "")
            if sym.endswith("USDT"):
                sym = sym[:-4]
            side = {"short": "шорт", "long": "лонг"}.get(
                str(tr.get("side") or ""), str(tr.get("side") or ""))
            pts.append([ts_ms, round(bal, 4), sym, side])
        papers.append({"name": name, "points": pts})
        x_min = start_ts if x_min is None else min(x_min, start_ts)
        x_max = max(x_max, pts[-1][0])
    return JSONResponse({"papers": papers,
                         "x_min": x_min if x_min is not None else x_max - 3_600_000,
                         "x_max": x_max, "start_balance": 200.0})


@app.get("/api/paper")
def api_paper():
    return JSONResponse(collectors.get_paper())


@app.get("/api/risk")
def api_risk():
    return JSONResponse(collectors.get_risk_params())


@app.get("/api/costs")
def api_costs():
    return JSONResponse(collectors.get_trading_costs())


@app.get("/api/stakes")
def api_stakes():
    return JSONResponse(collectors.get_stake_levels())


@app.get("/api/hypotheses")
def api_hypotheses():
    return JSONResponse(collectors.get_hypotheses())


@app.get("/api/market-data")
def api_market_data():
    return JSONResponse(collectors.get_market_data())


@app.get("/api/captures")
def api_captures():
    return JSONResponse(collectors.get_captures())


@app.get("/api/status")
def api_status():
    return JSONResponse(collectors.get_system_status())


@app.get("/api/logs")
def api_logs(n: int = Query(default=30, ge=1, le=200)):
    return JSONResponse(collectors.get_logs(n=n))


@app.get("/api/ob-collector")
def api_ob_collector():
    return JSONResponse(collectors.get_ob_collector())


@app.get("/api/candle-collector")
def api_candle_collector():
    return JSONResponse(collectors.get_candle_collector())


@app.get("/api/research-conclusion")
def api_research_conclusion():
    return JSONResponse(collectors.get_research_conclusion())


@app.get("/api/research-gate")
def api_research_gate():
    return JSONResponse(collectors.get_research_gate())


@app.get("/api/research-controller")
def api_research_controller():
    return JSONResponse(collectors.get_research_controller())


@app.get("/api/l2-screen")
def api_l2_screen():
    return JSONResponse(collectors.get_l2_screen())


@app.get("/api/alerts")
def api_alerts():
    return JSONResponse(collectors.get_alerts())


@app.get("/api/overview")
def api_overview():
    return JSONResponse(collectors.get_overview())


@app.get("/api/coverage")
def api_coverage():
    return JSONResponse(collectors.get_coverage())


@app.get("/api/collectors")
def api_collectors():
    return JSONResponse(collectors.get_collectors())


@app.get("/api/equity")
def api_equity():
    return JSONResponse(collectors.get_equity())


@app.get("/api/milestones")
def api_milestones():
    return JSONResponse(collectors.get_milestones())


@app.get("/api/stream")
async def api_stream():
    from config.settings import LOGS_DIR, ROOT
    async def event_gen():
        log_path = LOGS_DIR / "research_cycle.log"
        collector_log = ROOT / "collector" / "logs" / "marketdata.log"
        last_pos = 0
        last_collector_pos = 0
        if log_path.exists():
            last_pos = log_path.stat().st_size
        if collector_log.exists():
            last_collector_pos = collector_log.stat().st_size
        while True:
            try:
                if log_path.exists():
                    size = log_path.stat().st_size
                    if size > last_pos:
                        with open(log_path, "r") as f:
                            f.seek(last_pos)
                            new = f.read()
                        last_pos = size
                        for line in new.strip().splitlines():
                            yield f"data: {json.dumps({'source': 'orchestrator', 'line': line})}\n\n"
                if collector_log.exists():
                    size = collector_log.stat().st_size
                    if size > last_collector_pos:
                        with open(collector_log, "r") as f:
                            f.seek(last_collector_pos)
                            new = f.read()
                        last_collector_pos = size
                        for line in new.strip().splitlines():
                            yield f"data: {json.dumps({'source': 'collector', 'line': line})}\n\n"
            except Exception:
                pass
            await asyncio.sleep(2)
            yield ": keepalive\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8420, log_level="info")


if __name__ == "__main__":
    main()
