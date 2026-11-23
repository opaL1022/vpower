#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:15:00
# vPower S19: unit test of shim11 virtual DVFS on H200. B alone (vp_tenant6 gemm / ffma / triad, full GPU) under
# shim11 with VP_VDVFS=1; vf_milli fixed at 1000 / 700 / 500 (written into /dev/shm/vp_B after start). Reports it/s,
# NVML power / SM clock, spins issued. Expected (real DVFS): gemm/ffma slow ~1/vf if s~1, triad barely.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) $(date -Is)"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
OUT="$VP_DIR/s19_$SLURM_JOB_ID"; mkdir -p "$OUT"
T="$VP_DIR/vp_tenant6"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
setvf() { $PY - "$1" <<'PY'
import ctypes, mmap, os, sys, time
p = "/dev/shm/vp_B"
t0 = time.time()
while not (os.path.exists(p) and os.path.getsize(p) >= 19064):
    if time.time() - t0 > 30: sys.exit("no shm")
    time.sleep(0.05)
mm = mmap.mmap(os.open(p, os.O_RDWR), 19064)
ctypes.c_uint32.from_buffer(mm, 19056).value = int(sys.argv[1])
PY
}
for k in gemm ffma triad; do
  for vf in 1000 700 500; do
    rm -f /dev/shm/vp_B
    nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader -lms 200 > $OUT/$k.$vf.nvml 2>&1 & nv=$!
    LD_PRELOAD=$VP_DIR/vp_shim11.so VP_TENANT=B VP_VDVFS=1 VP_PROBE_MS=1000000000 timeout 60 "$T" --groups=native --kind=$k --secs=15 --tag=B > $OUT/$k.$vf.out 2>&1 &
    bp=$!
    setvf $vf
    wait $bp; kill $nv 2>/dev/null
    spins=$($PY -c "import mmap,os,ctypes;mm=mmap.mmap(os.open('/dev/shm/vp_B',os.O_RDONLY),19064,prot=mmap.PROT_READ);print(int.from_bytes(mm[19060:19064],'little'))")
    pw=$(awk -F', ' '{gsub(/ W/,"",$1); gsub(/ MHz/,"",$2); p+=$1; c+=$2; n++} END{printf "%.0f W %.0f MHz", p/n, c/n}' $OUT/$k.$vf.nvml)
    echo "$k vf=$vf: $(grep -h '^TENANT' $OUT/$k.$vf.out | cut -d, -f3,4,7,9) | $pw | spins=$spins"
  done
done
echo "== done $(date -Is)"
