"""gil_split.py -- who holds / waits for the GIL in the scheduler process (py-spy raw collapsed stacks).
usage: python3 gil_split.py <phase>.spyA.txt <phase>.spyB.txt <rate> <secs>
A = `py-spy record --threads --idle --native` (every thread every sample), B = `--threads --gil` (only the GIL holder).
Threads are classified by their Python frames: prefill worker (the `worker` closure of the decoupled loop in
sitecustomize), decode loop (event_loop_pdmux_async_overlap), other.
Reported per class:
  samples_A           = samples of this thread class in A (one per thread per sample)
  waiting_for_GIL     = A samples whose native stack is in take_gil (blocked trying to (re)acquire the GIL)
  holding_GIL (B)     = B samples of this class / (rate x secs) = share of wall time this class held the GIL
  top leaf frames     = where the class spends its GIL-holding time (B) and what it is doing in A
"""
import sys, collections
A, B, rate, secs = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])

def cls(stack):
    if "worker (" in stack and "sitecustomize" in stack:
        return "prefill worker"
    if "event_loop_pdmux_async_overlap" in stack:
        return "decode loop"
    return "other"

def read(f):
    out = []
    for line in open(f):
        line = line.rstrip("\n")
        if not line:
            continue
        st, _, n = line.rpartition(" ")
        try:
            out.append((st, int(n)))
        except ValueError:
            pass
    return out

def leaf(st, py_only=True):
    fr = st.split(";")
    if py_only:
        fr = [x for x in fr if ".py" in x]
    return fr[-1][:110] if fr else "?"

a, b = read(A), read(B)
tot = collections.Counter(); wait = collections.Counter(); hold = collections.Counter()
la = collections.defaultdict(collections.Counter); lb = collections.defaultdict(collections.Counter)
for st, n in a:
    c = cls(st); tot[c] += n
    if "take_gil" in st:
        wait[c] += n
    la[c][leaf(st, False) if "take_gil" not in st else "[waiting for GIL] " + leaf(st)] += n
for st, n in b:
    c = cls(st); hold[c] += n; lb[c][leaf(st)] += n
T = rate * secs
print(f"samples expected per thread ~{T:.0f}")
print("| thread class | samples A | waiting for GIL (share of its A samples) | holding GIL (share of wall time, B) |")
print("|--|--:|--:|--:|")
for c in ("prefill worker", "decode loop", "other"):
    print(f"| {c} | {tot[c]} | {wait[c] / max(1, tot[c]):.1%} | {hold[c] / T:.1%} |")
for c in ("prefill worker", "decode loop"):
    print(f"\n{c}: top GIL-holding leaf frames (B)")
    for k, v in lb[c].most_common(8):
        print(f"  {v / max(1, hold[c]):6.1%}  {k}")
    print(f"{c}: top leaf frames, all samples incl. native (A)")
    for k, v in la[c].most_common(8):
        print(f"  {v / max(1, tot[c]):6.1%}  {k}")
