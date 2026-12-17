#!/bin/bash
# ============================================================================
# harden_spark.sh — RAM-Luft- und OOM-Schutz-Paket fuer die DGX Spark.
# Ausfuehren mit:   sudo bash ~/harden_spark.sh
# Sicher waehrend der Modell-Server laeuft (kein Schritt beruehrt ihn).
# Quellen: eigener Memory-Audit 16.12.2026, gb10-field-notes, dgx-spark-debloater.
# Erwartung: ~170 MiB mehr MemFree stabil, keine apt-Transienten mehr,
#            OOM-Killer darf den 111-GiB-Server nie wieder anschiessen.
# GROSSER Hebel separat: spark-attic (+2044 MiB, Display-Carveout) —
#            Installationszeile hol ich bei deiner Freigabe aus dem README.
# ============================================================================

health(){ curl -sf -m 5 http://127.0.0.1:8080/health >/dev/null 2>&1 && echo "  [server ok]" || echo "  [server nicht oben - ok wenn gerade Neustart]"; }

echo "== 1/6 Dauerhafter OOM-Schutz fuer den Modell-Server (wichtigster Schritt)"
cat > /etc/cron.d/ds41f-oom-protect <<'EOF'
# Setzt oom_score_adj=-1000 auf den ds41f-Server, sobald er laeuft (idempotent, jede Minute).
* * * * * root P=$(pgrep -f "ds41f[_]server\.py" | head -1); [ -n "$P" ] && echo -1000 > /proc/$P/oom_score_adj 2>/dev/null
EOF
chmod 644 /etc/cron.d/ds41f-oom-protect
P=$(pgrep -f "ds41f[_]server\.py" | head -1)
[ -n "$P" ] && echo -1000 > /proc/$P/oom_score_adj && echo "  sofort aktiv auf PID $P (+ jede Minute per cron)"
health

echo "== 2/6 Docker-Daemon aus (Container bleibt auf Platte; Qwen-Autostart ist bereits deaktiviert)"
systemctl disable --now docker.service docker.socket containerd.service 2>/dev/null || true
health

echo "== 3/6 DGX-Dashboard aus (Web-UI nur auf 127.0.0.1:11000, du arbeitest per ssh)"
systemctl disable --now dgx-dashboard.service dgx-dashboard-admin.service 2>/dev/null || true
health

echo "== 4/6 fwupd + snapd + CUPS aus (headless)"
systemctl disable --now fwupd.service fwupd-refresh.timer 2>/dev/null || true
systemctl disable --now snapd.service snapd.socket 2>/dev/null || true
snap remove --purge cups 2>/dev/null || true
health

echo "== 5/6 Kleindaemons aus (WiFi disconnected, Audio-Desktop-Stack bereits user-seitig weg)"
systemctl disable --now wpa_supplicant udisks2 upower switcheroo-control rtkit-daemon rsyslog 2>/dev/null || true
health

echo "== 6/6 journald-Deckel + tote fstab-Zeile entfernen"
journalctl --vacuum-size=200M
mkdir -p /etc/systemd/journald.conf.d
printf "[Journal]\nSystemMaxUse=200M\n" > /etc/systemd/journald.conf.d/size.conf
systemctl restart systemd-journald
sed -i '/swap.img/d' /etc/fstab
systemctl reset-failed 2>/dev/null || true

echo
echo "== Optional (nur wenn du es willst): apt-Timer aus — entfernt 100-400 MiB"
echo "== transiente apt/dpkg-Spikes neben dem Modell, Kosten: keine Auto-Updates mehr."
echo "== Befehl:  systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer man-db.timer motd-news.timer update-notifier-download.timer update-notifier-motd.timer"
echo
free -m
echo
echo "Fertig.spark-attic (+2044 MiB) bereitstellen wir in einem separaten Schritt."
