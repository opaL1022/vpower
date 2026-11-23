#!/usr/bin/env python3
"""Sample power/clock sensors to CSV. usage: mon.py <out.csv> [period_s=0.1]
Columns: t_s, ppt_w (hwmon power1_average), socket_w, gfx_w, cores_w (gpu_metrics v3_0), sclk_mhz, gfx_act, dram_r, dram_w, temp_c, vddgfx_mv, vddnb_mv (hwmon in0/in1)
gpu_metrics v3_0 offsets taken from the kernel struct and checked against live values on this machine (see README)."""
import struct, sys, time
G = "/sys/class/drm/card1/device/gpu_metrics"
import glob
H = glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*")[0]
out, period = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
def u16(b, o): return struct.unpack_from("<H", b, o)[0]
def u32(b, o): return struct.unpack_from("<I", b, o)[0]
with open(out, "w", buffering=1) as f:
    f.write("t_s,ppt_w,socket_w,gfx_w,cores_w,sclk_mhz,gfx_act,dram_r,dram_w,temp_c,vddgfx_mv,vddnb_mv\n")
    while True:
        b = open(G, "rb").read()
        ppt = int(open(H + "/power1_average").read()) / 1e6
        f.write(f"{time.time():.3f},{ppt:.2f},{u32(b,112)/1e3:.2f},{u32(b,124)/1e3:.2f},{u32(b,132)/1e3:.2f},"
                f"{u16(b,174)},{u16(b,42)},{u16(b,94)},{u16(b,96)},{u16(b,4)/100:.1f},"
                f"{open(H+'/in0_input').read().strip()},{open(H+'/in1_input').read().strip()}\n")
        time.sleep(period)
