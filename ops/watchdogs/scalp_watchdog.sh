#!/bin/bash
# Сторож живого контура: если marketdata перестал писать сделки или
# scalp_ws перестал писать heartbeat в лог — перезапускаем сервис.
set -u
ROOT=/home/vlad/Документы/построение
LOG="$ROOT/logs/scalp_watchdog.log"
now=$(date +%s)
restart() {
    echo "$(date -Is) $1: $2 — перезапуск" >> "$LOG"
    systemctl --user restart "$1"
}

latest=$(find "$ROOT/collector/data/market/trades/linear" -name "$(date -u +%F).parquet" \
         -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
if [ -n "${latest:-}" ]; then
    age=$((now - latest))
    if [ "$age" -gt 900 ]; then
        restart bybit_marketdata "нет свежих сделок ${age}с"
    fi
fi

ws_log="$ROOT/logs/scalp_ws.log"
if [ -f "$ws_log" ]; then
    age=$((now - $(stat -c %Y "$ws_log")))
    if [ "$age" -gt 900 ]; then
        restart scalp_ws "лог не обновлялся ${age}с"
    fi
fi
