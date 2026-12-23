"""assemble.py <live.mp4> <live_narr.txt> <out_dir>: concat Manim scenes + live clip, write SRT, burn subtitles."""
import subprocess, sys, os
V = "media/videos/scenes/1080p30"
order = ["S00Title", "S01Problem", "S02Loop", "S03Prio", "S04Fctx", "S05Defer", "S06Pgraph", "S07Bwa",
         "S08Eagle", "S09Kernel", "LIVE", "S10LiveRes", "S11Results", "S12AI", "S13End"]
live, live_narr, out = sys.argv[1], sys.argv[2], sys.argv[3]
narr, cur = {}, None
for l in open("narration.txt").read().splitlines() + ["@LIVE"] + open(live_narr).read().splitlines():
    if not l.strip(): continue
    if l.startswith("@"): cur = l[1:].strip(); narr.setdefault(cur, []); continue
    narr[cur].append(l)
def dur(f): return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))
files = [(s, live if s == "LIVE" else f"{V}/{s}.mp4") for s in order]
files = [(s, f) for s, f in files if os.path.exists(f)]
def ts(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
srt, k, t0 = [], 1, 0.0
with open(f"{out}/list.txt", "w") as L:
    for s, f in files:
        d = dur(f); L.write(f"file '{os.path.abspath(f)}'\n")
        lines = narr.get(s, [])
        if lines and "|" in lines[0]:
            for x in lines:
                a, b, txt = x.split("|", 2)
                srt.append(f"{k}\n{ts(t0 + float(a))} --> {ts(t0 + float(b))}\n{txt}\n"); k += 1
        elif lines:
            a0, span = t0 + 0.4, d - 0.9
            tot = sum(len(x) for x in lines); a = a0
            for x in lines:
                b = a + span * len(x) / tot
                srt.append(f"{k}\n{ts(a)} --> {ts(b - 0.12)}\n{x}\n"); k += 1; a = b
        print(f"{s:12s} start {t0:7.2f}  dur {d:6.2f}")
        t0 += d
open(f"{out}/demo.srt", "w").write("\n".join(srt))
print("total", round(t0, 2))
