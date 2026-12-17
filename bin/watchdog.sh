#!/bin/bash
# haelt den ds41f-Server am Leben: /health-Check alle 2 Min, Neustart bei Ausfall
if ! curl -sf -m 5 http://127.0.0.1:8080/health > /dev/null 2>&1; then
  if ! pgrep -f "ds41f_server\.py" > /dev/null; then
    echo "[watchdog] $(date '+%F %T') down -> restart" >> "$HOME/ds41f-watchdog.log"
    bash "$HOME/ds41f-serve.sh"
  fi
fi
