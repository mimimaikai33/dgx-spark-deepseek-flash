# The GB10 clock latch and how to keep the box out of it

Observed on our DGX Spark (GB10, BIOS 5.36_0ACUM028): after the first NTP sync of a
boot, the GPU ran at **~611 MHz / ~14 W at 96 % utilization** under every load (a pure
torch matmul and a 148k-token prefill alike), while idle still showed 1989 MHz.
Decode collapsed accordingly; a healthy box had measured 44–51 tok/s.

## Signature

All of these appear together:

| Signal | Latched | Healthy |
|---|---|---|
| `nvidia-smi` clocks under load | 604–611 MHz, 96 % util, 12.5–14 W, P0 | ~1969–1989 MHz, ~30–55 W |
| Fan tachometers (`/sys/bus/acpi/devices/PNP0C0B:0*/fan_speed_rpm`) | 0 / 0 RPM | ~2400 RPM |
| `rtc0` / `rtc1` `since_epoch` | I/O error or frozen | advancing |
| Timing | after the first NTP sync of a boot (and every ~11 min) | — |

## Cause

NVIDIA developer forum topic 391208 (2026-12-05): the kernel writes the system time into
the hardware clock via UEFI `SetTime` (EC mailbox command `05 02`) 0.5–1 s after the first
NTP sync of every boot. That write goes to the embedded controller through the same
mailbox as fan/thermal traffic (ACPI + Arm FF-A). When they collide, the EC stops
publishing the power budget: the SoC falls back to fail-safe limits (package 20 W instead
of 140 W) and the GPU is capped at ~611 MHz / ~14 W. Fans report 0 RPM because the EC
stopped serving telemetry.

The EC stays powered through a warm reboot — **only removing AC power clears the latch.**

## Prevention (do this on every box, once)

```bash
sudo bash bin/ec-latch-fix.sh
```

It installs `chrony` and removes `rtcsync`, so the kernel keeps `STA_UNSYNC` set and
never writes the hardware clock (NTP still disciplines the system time). The script
verifies `STA_UNSYNC=True` via `adjtimex`.

Second trigger: a warm reboot issued within ~30 s after heavy GPU load can latch even
with the fix in place. `bin/safe-reboot.sh` idles the GPU for 120 s before rebooting.

`bin/watchdog.sh` checks `rtc0` once per boot and writes one alert line to
`~/ec-latch-alert.log` when it is frozen or erroring.

## Check whether a box is latched

```bash
bash bin/verify-health.sh
```

Under its 8 s matmul load a healthy box shows ~1969–1989 MHz / 30+ W (we measured
1969 MHz / 54.7 W / 94 % / 58 °C), fans ~2400 RPM, rtc advancing, `STA_UNSYNC=True`.

## Recovery

1. Make sure `bin/ec-latch-fix.sh` has run (the fix must be on disk before power-off).
2. `sudo shutdown -h now`, unplug AC power for 1–5 minutes, power on.
3. Verify with `bash bin/verify-health.sh`.

A warm reboot does **not** clear the latch. If you notice the box is latched mid-run,
stop heavy jobs and schedule the power cycle — a latched box makes every benchmark
number meaningless (it halves-or-worse decode throughput while every request still
succeeds).
