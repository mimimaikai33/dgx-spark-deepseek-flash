#!/bin/bash
# ============================================================================
# harden.sh — RAM-headroom and OOM-protection bundle for the DGX Spark.
# Run as root:   sudo bash bin/harden.sh
# Safe while the model server is running (no step touches it).
# Sources: our memory audit, gb10-field-notes, dgx-spark-debloater.
# Expected: ~170 MiB more stable MemFree, no apt transient spikes, and the
#           OOM killer can never pick the 111-GiB model server again.
# Bigger, separate lever: spark-attic (+2044 MiB display carveout, see
#           docs/memory.md) — install it by hand from its README.
# ============================================================================

health(){ curl -sf -m 5 http://127.0.0.1:8080/health >/dev/null 2>&1 && echo "  [server ok]" || echo "  [server not up - fine if it is restarting]"; }

echo "== 1/6 Persistent OOM protection for the model server (most important)"
cat > /etc/cron.d/ds41f-oom-protect <<'EOF'
# Sets oom_score_adj=-1000 on the ds41f server as soon as it runs (idempotent, every minute).
* * * * * root P=$(pgrep -f "ds41f[_]server\.py" | head -1); [ -n "$P" ] && echo -1000 > /proc/$P/oom_score_adj 2>/dev/null
EOF
chmod 644 /etc/cron.d/ds41f-oom-protect
P=$(pgrep -f "ds41f[_]server\.py" | head -1)
[ -n "$P" ] && echo -1000 > /proc/$P/oom_score_adj && echo "  active now on PID $P (and every minute via cron)"
health

echo "== 2/6 Docker daemon off (containers stay on disk)"
systemctl disable --now docker.service docker.socket containerd.service 2>/dev/null || true
health

echo "== 3/6 DGX dashboard off (web UI on 127.0.0.1:11000 only; you work over ssh)"
systemctl disable --now dgx-dashboard.service dgx-dashboard-admin.service 2>/dev/null || true
health

echo "== 4/6 fwupd + snapd + CUPS off (headless)"
systemctl disable --now fwupd.service fwupd-refresh.timer 2>/dev/null || true
systemctl disable --now snapd.service snapd.socket 2>/dev/null || true
snap remove --purge cups 2>/dev/null || true
health

echo "== 5/6 Small daemons off (WiFi disconnected, audio desktop stack already gone user-side)"
systemctl disable --now wpa_supplicant udisks2 upower switcheroo-control rtkit-daemon rsyslog 2>/dev/null || true
health

echo "== 6/6 journald cap + remove dead fstab line"
journalctl --vacuum-size=200M
mkdir -p /etc/systemd/journald.conf.d
printf "[Journal]\nSystemMaxUse=200M\n" > /etc/systemd/journald.conf.d/size.conf
systemctl restart systemd-journald
sed -i '/swap.img/d' /etc/fstab
systemctl reset-failed 2>/dev/null || true

echo
echo "== Optional: disable apt timers — removes 100-400 MiB transient apt/dpkg spikes"
echo "== next to the model; cost: no automatic updates."
echo "== Command:  systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer man-db.timer motd-news.timer update-notifier-download.timer update-notifier-motd.timer"
echo
free -m
echo
echo "Done. The spark-attic (+2044 MiB) carveout is a separate manual step."
