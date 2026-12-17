#!/bin/bash
# golden-night.sh — separate golden run (starts ONLY on explicit signal):
#   stop the server -> golden panel (435 cases, ~50 min) -> start the server again.
# Usage: bash bin/golden-night.sh
# Expects the scoring harness on the box: $HOME/golden_run.sh
# (writes $HOME/golden_score_result.json).
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NL=$HOME/golden_night.log
log(){ echo "[gn] $* $(date +%T)" | tee -a "$NL"; }

log "=== GOLDEN NIGHT START"
if pgrep -f "ds41f[_]server[.]py" > /dev/null; then
  log "stopping server for scoring"
  pkill -f "ds41f[_]server[.]py"
  sleep 8
  while pgrep -f "ds41f[_]server[.]py" > /dev/null; do sleep 2; done
fi

log "starting golden panel (435 cases, ~50 min)"
bash "$HOME/golden_run.sh" >> "$NL" 2>&1
while pgrep -f "golden[_]score[.]py" > /dev/null; do sleep 30; done

if [ -f "$HOME/golden_score_result.json" ]; then
  log "golden result written"
  python3 -c "
import json
d=json.load(open('$HOME/golden_score_result.json'))
print('[gn] summary:', json.dumps({k: d[k] for k in list(d)[:8]}))" 2>/dev/null | tee -a "$NL"
else
  log "WARN: result file missing - check ~/golden_score.log"
fi

log "starting server again"
bash "$SCRIPT_DIR/serve.sh"
ok=0
for i in $(seq 1 60); do
  sleep 10
  if curl -sf -m 5 http://127.0.0.1:8080/health > /dev/null 2>&1; then ok=1; break; fi
done
if [ "$ok" = 1 ]; then log "server healthy again"; else log "SERVER NOT HEALTHY - check ~/ds41f-server.log"; fi
log "=== GOLDEN NIGHT DONE"
