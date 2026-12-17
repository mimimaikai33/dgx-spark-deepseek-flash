#!/bin/bash
# Quick GB10 power-state health probe (EC latch check).
# Healthy: under GPU load ~1980+ MHz / ~30+ W; fan tachos > 0 RPM; rtc advancing.
# See docs/ec-latch.md.
echo "== idle =="
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv,noheader
echo "== rtc =="
for r in /sys/class/rtc/rtc0 /sys/class/rtc/rtc1; do
  printf "%s: %s\n" "$r" "$(cat $r/since_epoch 2>&1 | head -1)"
done
echo "== fans (rpm) =="
cat /sys/bus/acpi/devices/PNP0C0B:0*/fan_speed_rpm 2>/dev/null | tr '\n' ' '; echo
echo "== STA_UNSYNC =="
python3 - <<'EOF'
import ctypes
b = ctypes.create_string_buffer(256); ctypes.CDLL(None).adjtimex(b)
s = int.from_bytes(b.raw[40:44], "little")
print(f"status=0x{s:x} STA_UNSYNC={bool(s & 0x40)}")
EOF
echo "== load test (~8 s matmul) =="
( "${PYTHON:-$HOME/venvs/exl3/bin/python}" - <<'EOF'
import torch, time
torch.cuda.init()
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
t0 = time.time(); n = 0
while time.time() - t0 < 8:
    c = a @ b; n += 1
torch.cuda.synchronize()
print("matmuls:", n)
EOF
) &
LPID=$!
sleep 4
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu,temperature.gpu --format=csv,noheader
wait $LPID
echo "== after load =="
nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader
