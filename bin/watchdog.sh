#!/bin/bash
# Keeps the ds41f server alive: /health check (cron */2), restart when dead.
# Does NOT restart while ~/golden.lock exists (exclusive quality panel run).
#
# EC-latch detector (NVIDIA developer forum topic 391208): when the embedded
# controller stops publishing the power budget, rtc0 freezes (since_epoch reads
# E/A error or stops advancing) and the GPU runs at ~611 MHz / ~14 W under load.
# One alert per boot is written to ~/ec-latch-alert.log.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BOOT=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null | cut -c1-8)
ALERT_FLAG="$HOME/.ec-latch-alert.${BOOT:-unknown}"
if [ ! -f "$ALERT_FLAG" ]; then
  R1=$(cat /sys/class/rtc/rtc0/since_epoch 2>/dev/null || true)
  sleep 1
  R2=$(cat /sys/class/rtc/rtc0/since_epoch 2>/dev/null || true)
  if [ -z "$R1" ] || [ -z "$R2" ] || [ "$R1" = "$R2" ]; then
    echo "[watchdog] $(date '+%F %T') EC LATCH SUSPECTED: rtc0='${R1:-ERR}' rtc0+1s='${R2:-ERR}' -> GPU capped ~611 MHz / ~14 W. Recovery: AC power cycle (unplug 1-5 min); prevention: bin/ec-latch-fix.sh" >> "$HOME/ec-latch-alert.log"
    touch "$ALERT_FLAG"
  fi
fi

if [ -f "$HOME/golden.lock" ]; then exit 0; fi
if ! curl -sf -m 5 http://127.0.0.1:8080/health > /dev/null 2>&1; then
  if ! pgrep -f "ds41f[_]server[.]py" > /dev/null; then
    echo "[watchdog] $(date '+%F %T') down -> restart" >> "$HOME/ds41f-watchdog.log"
    bash "$SCRIPT_DIR/serve.sh"
  fi
fi
