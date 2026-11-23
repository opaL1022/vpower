#!/usr/bin/env python3
"""Hold a tenant's launches for --delay seconds, then release it and print the release time (step onset for lag tests).
Usage: vp_onset.py <tenant> --hold_after 1 --delay 15"""
import argparse, mmap, os, struct, time
ap = argparse.ArgumentParser()
ap.add_argument("tenant")
ap.add_argument("--hold_after", type=float, default=1.0)
ap.add_argument("--delay", type=float, default=15.0)
a = ap.parse_args()
PAUSE = 6732  # vp_shm14.h offset of pause
path = f"/dev/shm/vp_{a.tenant}"
while not (os.path.exists(path) and os.path.getsize(path) > PAUSE):
    time.sleep(0.05)
m = mmap.mmap(os.open(path, os.O_RDWR), 0)
time.sleep(a.hold_after)
t_end = time.time() + a.delay
while time.time() < t_end:  # re-assert: the controller's start-up power probe clears pause once
    struct.pack_into("<I", m, PAUSE, 1)
    time.sleep(0.02)
struct.pack_into("<I", m, PAUSE, 0)
print(f"onset {time.time():.3f}", flush=True)
