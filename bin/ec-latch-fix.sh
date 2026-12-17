#!/bin/bash
# ---------------------------------------------------------------------------
# DGX Spark GB10 EC-latch prevention (NVIDIA forum topic 391208, 2026-12-05)
#
# The kernel writes the system time into the hardware clock via UEFI SetTime
# (EC mailbox cmd 05 02) after every NTP sync.  That write can collide with
# ACPI/FF-A thermal/fan traffic on the same EC mailbox.  When it does, the
# embedded controller stops publishing the power budget and the SoC falls
# back to fail-safe limits (package 20 W instead of 140 W): the GPU then
# sits at ~611 MHz / ~14 W under full load, fans tach 0 RPM.
#
# Workaround (keeps NTP): chrony WITHOUT rtcsync leaves STA_UNSYNC set, so
# the kernel never writes the hardware clock.  Run once as root:
#     sudo bash bin/ec-latch-fix.sh
# It does NOT clear an already-latched machine — that needs an AC power cycle.
# See docs/ec-latch.md.
# ---------------------------------------------------------------------------
set -euo pipefail

if ! command -v chronyd >/dev/null 2>&1; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y chrony
fi

systemctl disable --now systemd-timesyncd 2>/dev/null || true
systemctl mask systemd-timesyncd 2>/dev/null || true

if [ -f /etc/chrony/chrony.conf ]; then
  cp -n /etc/chrony/chrony.conf /etc/chrony/chrony.conf.bak-ec-latch 2>/dev/null || true
  sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf
  grep -qE '^[[:space:]]*#?[[:space:]]*rtcsync' /etc/chrony/chrony.conf || echo '# rtcsync' >> /etc/chrony/chrony.conf
fi

systemctl enable --now chrony
systemctl restart chrony
sleep 3

chronyc tracking | sed -n 1,4p

python3 - <<'EOF'
import ctypes
b = ctypes.create_string_buffer(256)
ctypes.CDLL(None).adjtimex(b)
status = int.from_bytes(b.raw[40:44], "little")
print(f"status=0x{status:x} STA_UNSYNC={bool(status & 0x40)}")
if not (status & 0x40):
    raise SystemExit("FAIL: STA_UNSYNC is not set - the kernel would still write the hardware clock")
print("OK: kernel will not write the hardware clock (rtcsync off)")
EOF
