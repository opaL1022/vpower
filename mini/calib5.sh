#!/bin/bash
# host-side calibration: phase byte in /dev/shm/vp_calib (3 = starting soon, 1 = low clock, 2 = ending soon, 0 = normal)
umask 077
while true; do
  printf 3 > /dev/shm/vp_calib; sleep 0.2
  sudo -n /usr/local/sbin/vp-gpuclk set 1450 >/dev/null; sleep 0.02; printf 1 > /dev/shm/vp_calib; sleep 0.6
  printf 2 > /dev/shm/vp_calib; sleep 0.25
  sudo -n /usr/local/sbin/vp-gpuclk set 2900 >/dev/null; sleep 0.05; printf 0 > /dev/shm/vp_calib; sleep 5
done
