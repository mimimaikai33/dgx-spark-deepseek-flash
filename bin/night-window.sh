#!/bin/bash
# ============================================================================
# night_window.sh — Wartungsfenster (ein Kommando, abends):
#   1. Server stoppen
#   2. A/B-Probes: dynamisches Drafting (-dds -ndt 6), Hybrid-Copy-Drafting
#      (-hdt 32), NGRAM-RAM-Cache (EXL3_NGRAM_CACHE_MB=512), Prefill-Chunk 4096
#   3. Gewinner kombinieren, Kombi-Probe; wenn NGRAM gewinnt: 190k-Fill-Beweis
#      mit Guard (RAM-Profil darf nie unveraendert ausgeliefert werden)
#   4. Serve-Skript mit Gewinner-Flags patchen
#   5. Golden-Run (435 Faelle Qualitaets-Panel)
#   6. Server mit finaler Konfig starten + Health-Check
#   7. Bericht: ~/night_report.json
# Alle Knobs sind qualitaetsneutral (spekulatives Drafting = exakt verifiziert,
# NGRAM-Cache = reiner IO-Cache, Chunk = rein mechanisch).
# ============================================================================
set -u
exec 9> $HOME/night.lock
flock -n 9 || { echo "[nw] another night window is running"; exit 1; }

NL=$HOME/night.log
BASE_DEC=27.81      # probe3 job1_24k (MTP, HC_FOLD=1, rcs 0.5) - A/B-Nullpunkt
BASE_PRE=285.5      # probe3 job1_24k prefill_tok_s
GUARD_FLOOR_CG=40
GUARD_GRACE_S=240
WIN_DEC=1.05         # Knob gilt als Gewinner ab +5 %

log(){ echo "[nw] $* $(date +%T)" | tee -a "$NL"; }

decode_of(){ python3 -c "import json;d=json.load(open('$1'));print(d.get('job1_24k',{}).get('decode_tok_s') or 0)" 2>/dev/null || echo 0; }
prefill_of(){ python3 -c "import json;d=json.load(open('$1'));print(d.get('job1_24k',{}).get('prefill_tok_s') or 0)" 2>/dev/null || echo 0; }
fill_ok(){ python3 -c "
import json,sys
try:
    d=json.load(open('$1'))
    j=d.get('job3_fill',{})
    sys.exit(0 if j.get('decode_tok_s',0)>0 else 1)
except Exception:
    sys.exit(1)" 2>/dev/null; }

run_probe(){ # $1 name  $2 out.json  $3 env-string  $4..: zusaetzliche python-args
  local name=$1 out=$2 envs=$3; shift 3
  log "--- PROBE $name start"
  env -u HF_TOKEN $envs EXL3_DSPARK_CONF=0.4 EXL3_HC_FOLD=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas \
    ~/venvs/exl3/bin/python -u ~/probe_wiring.py -m $HOME/models/ds41f-tekos-160 \
    -mtp -cs 200704 -ccs 0 -rcs 0.5 -embd "$@" \
    --prompt-tokens 24000 --fill-tokens 512 --new 64 --out "$out" > "${out%.json}.log" 2>&1 &
  local pid=$!
  ( t0=$SECONDS; i=0
    while kill -0 $pid 2>/dev/null; do
      av=$(awk '/MemAvailable/{print int($2/10485.76)}' /proc/meminfo)
      el=$((SECONDS-t0)); i=$((i+1))
      if [ $((i % 25)) -eq 0 ]; then echo "[nw]   $name t=${el}s avail=${av}cGiB $(date +%T)" >> "$NL"; fi
      if [ "$el" -gt "$GUARD_GRACE_S" ] && [ "$av" -lt "$GUARD_FLOOR_CG" ]; then
        echo "[nw]   $name GUARD kill at ${av}cGiB $(date +%T)" >> "$NL"
        kill -9 $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null; break
      fi
      sleep 2
    done ) &
  local gpid=$!
  wait $pid; local rc=$?
  kill $gpid 2>/dev/null; wait $gpid 2>/dev/null
  sleep 8
  log "--- PROBE $name rc=$rc decode=$(decode_of "$out") prefill=$(prefill_of "$out")"
}

# ---------------------------------------------------------------- 1. Server stoppen
log "=== NIGHT WINDOW START"
if pgrep -f "ds41f[_]server\.py" > /dev/null; then
  log "stopping server"
  pkill -f "ds41f[_]server\.py"
  sleep 8
  while pgrep -f "ds41f[_]server\.py" > /dev/null; do sleep 2; done
fi
free -g | sed -n 2p | tee -a "$NL"

# ---------------------------------------------------------------- 2. A/B-Probes
run_probe dds   $HOME/ab_dds.json   ""                       -dds -ndt 6
run_probe hdt   $HOME/ab_hdt.json   ""                       -hdt 32
run_probe ngram $HOME/ab_ngram.json "EXL3_NGRAM_CACHE_MB=512"
run_probe chunk $HOME/ab_chunk.json ""                       --chunk 4096

B=$(decode_of $HOME/ab_dds.json)
C=$(decode_of $HOME/ab_hdt.json)
D=$(decode_of $HOME/ab_ngram.json)
E_PRE=$(prefill_of $HOME/ab_chunk.json)
log "baseline dec=$BASE_DEC pre=$BASE_PRE | dds=$B hdt=$C ngram=$D chunk_pre=$E_PRE"

# ---------------------------------------------------------------- 3. Gewinner bestimmen
FLAGS=""; NGRAM=""; ADOPTED=""
python3 -c "exit(0 if $B >= $BASE_DEC*$WIN_DEC else 1)" && { FLAGS="$FLAGS -dds -ndt 6"; ADOPTED="$ADOPTED dds"; }
python3 -c "exit(0 if $C >= $BASE_DEC*$WIN_DEC else 1)" && { FLAGS="$FLAGS -hdt 32"; ADOPTED="$ADOPTED hdt"; }
python3 -c "exit(0 if $D >= $BASE_DEC*$WIN_DEC else 1)" && { NGRAM="EXL3_NGRAM_CACHE_MB=512"; ADOPTED="$ADOPTED ngram"; }
python3 -c "exit(0 if $E_PRE >= $BASE_PRE*$WIN_DEC else 1)" && { FLAGS="$FLAGS --prefill-chunk 4096"; ADOPTED="$ADOPTED chunk"; }
log "adopted:$ADOPTED flags:'$FLAGS' ngram:'$NGRAM'"

BEST=$(python3 -c "print(max($BASE_DEC, $B, $C, $D))")

# Kombi-Probe (nur wenn Knobs gewannen)
if [ -n "$FLAGS" ] || [ -n "$NGRAM" ]; then
  # shellcheck disable=SC2086
  run_probe combo $HOME/ab_combo.json "$NGRAM" $FLAGS
  F=$(decode_of $HOME/ab_combo.json)
  log "combo dec=$F (best single/base=$BEST)"
  if python3 -c "exit(0 if $F >= $BEST*0.98 else 1)"; then
    log "combo ships (F=$F >= 0.98*$BEST)"
  else
    log "combo worse than best single - falling back to best single knob"
    FLAGS=""; NGRAM=""
    if python3 -c "exit(0 if $D >= $BASE_DEC*$WIN_DEC and $D >= $B and $D >= $C else 1)"; then NGRAM="EXL3_NGRAM_CACHE_MB=512"; ADOPTED="ngram"; FLAGS=""
    elif python3 -c "exit(0 if $B >= $C and $B >= $D and $B >= $BASE_DEC*$WIN_DEC else 1)"; then FLAGS="-dds -ndt 6"; ADOPTED="dds"; NGRAM=""
    elif python3 -c "exit(0 if $C >= $D and $C >= $BASE_DEC*$WIN_DEC else 1)"; then FLAGS="-hdt 32"; ADOPTED="hdt"; NGRAM=""
    else ADOPTED="none"; fi
  fi
  # RAM-Beweis: wenn NGRAM in der finalen Konfig ist, 190k-Fill mit Guard
  if [ -n "$NGRAM" ]; then
    log "ngram adopted - running 190k fill proof (RAM profile must hold)"
    # shellcheck disable=SC2086
    run_probe fill190 $HOME/ab_fill190.json "$NGRAM" $FLAGS --fill-tokens 190000
    if ! fill_ok $HOME/ab_fill190.json; then
      log "190k fill proof FAILED - dropping ngram from final config"
      NGRAM=""; ADOPTED=$(echo "$ADOPTED" | sed 's/ngram//')
    else
      log "190k fill proof OK: dec_at_190k=$(python3 -c "import json;print(json.load(open('$HOME/ab_fill190.json'))['job3_fill']['decode_tok_s'])")"
    fi
  fi
else
  log "no knob reached the +5% bar - shipping baseline config unchanged"
fi

# ---------------------------------------------------------------- 4. Serve-Skript patchen
~/venvs/exl3/bin/python $HOME/patch_serve_winner.py "$FLAGS" "$NGRAM" 2>&1 | tee -a "$NL"
log "serve script now:"
grep -n "EXL3_\|rcs\|dds\|hdt\|prefill-chunk" $HOME/ds41f-serve.sh | sed -n "1,10p" | tee -a "$NL"

# ---------------------------------------------------------------- 5. Golden-Run
# Golden-Panel laeuft NUR separat auf ausdrueckliches Signal: bash ~/golden_night.sh
log "golden run deferred (own command: ~/golden_night.sh)"

# ---------------------------------------------------------------- 6. Server starten
log "starting server with final config"
bash $HOME/ds41f-serve.sh
ok=0
for i in $(seq 1 60); do
  sleep 10
  if curl -sf -m 5 http://127.0.0.1:8080/health > /dev/null 2>&1; then ok=1; break; fi
done
if [ "$ok" = 1 ]; then log "server healthy after restart"; else log "SERVER NOT HEALTHY - check ~/ds41f-server.log"; fi
curl -s -m 20 -X POST http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Sag nur: OK"}],"max_tokens":10}' | head -c 200 >> "$NL"

# ---------------------------------------------------------------- 7. Bericht
python3 - <<'PYEOF' | tee -a "$NL"
import json
def dec(p, k="job1_24k"):
    try: return json.load(open(p)).get(k, {}).get("decode_tok_s")
    except Exception: return None
report = {
    "baseline": {"decode_24k": 27.81, "prefill_24k": 285.5},
    "probes": {"dds": dec("$HOME/ab_dds.json"),
               "hdt": dec("$HOME/ab_hdt.json"),
               "ngram": dec("$HOME/ab_ngram.json"),
               "chunk_prefill": None,
               "combo": dec("$HOME/ab_combo.json"),
               "fill190_ngram": dec("$HOME/ab_fill190.json", "job3_fill")},
    "adopted": None, "golden": "$HOME/golden_score_result.json",
}
try:
    report["probes"]["chunk_prefill"] = json.load(open("$HOME/ab_chunk.json")).get("job1_24k", {}).get("prefill_tok_s")
except Exception: pass
import re
s = open("$HOME/ds41f-serve.sh").read()
report["adopted"] = {"flags": " ".join(re.findall(r"(?:-dds|-ndt \d+|-hdt \d+|--prefill-chunk \d+)", s)),
                     "ngram": "EXL3_NGRAM_CACHE_MB" in s}
json.dump(report, open("$HOME/night_report.json", "w"), indent=1)
print("[nw] report -> $HOME/night_report.json")
print(json.dumps(report, indent=1))
PYEOF
log "=== NIGHT WINDOW DONE"
