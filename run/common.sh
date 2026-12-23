# Sourced by the other scripts. No set -e / -u on purpose: failures are checked where they matter.
umask 077
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$REPO/run/config.sh" ] && . "$REPO/run/config.sh"
. "$REPO/run/config.example.sh"
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
case "$VP_PY" in */*) export PATH="$(dirname "$VP_PY"):$PATH" ;; esac   # tools of the same environment (SGLang JIT-compiles kernels with its ninja)
BUILD="$VP_WORK/build"; PROMPTS="$VP_WORK/prompts"
die() { echo "ERROR: $*" >&2; exit 1; }
# workload -> input/output length, context length, prompt-file letter, controller SLO before the solo run, reference solo run
workload() {
  CTX=4096; SLO_TPOT=27.1; SLO_TTFT=281
  case "$1" in
    a) OL=256; POOL=a; REF=972794_g0_mixed_a ;;                                         # 2048 in / 256 out
    b) OL=512; POOL=b; REF=974967_g0_mixed_b ;;                                         # 512 / 512
    c) OL=256; POOL=c; REF=972794_g4_mixed_c; CTX=9216; SLO_TPOT=28.2; SLO_TTFT=1090 ;; # 8192 / 256
    d) OL=256; POOL=m; REF=974967_g4_mixed_d; CTX=9216 ;;                               # 80% 512 + 20% 8192 / 256
    *) die "workload must be a, b, c or d (got '$1')" ;;
  esac
  REF="${VP_REF_SOLO:-$REPO/results/lad/ref/$REF.solo.json}"
}
