#!/bin/bash
# Second EC-latch trigger (NVIDIA forum topic 391208 follow-up): a warm reboot
# issued within ~30 s after heavy GPU load can come up latched even with the
# chrony fix in place. Let the GPU idle 2 minutes before rebooting.
# Usage:  bash bin/safe-reboot.sh
echo "letting the GPU cool down for 120 s before reboot ..."
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv,noheader
sleep 120
echo "rebooting now"
sudo reboot
