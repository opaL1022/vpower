#!/bin/bash
# matched.sh -- same load, two arrangements: (1) one process, two llama_contexts sharing one copy of the weights;
# (2) two processes, each loading its own weights, no CU mask.  Load ((b)-like): decode B=16 seqs @ 512 ctx,
# prefill 512-token prompts back to back.  Decode runs 30 s; prefill runs during the middle 10 s.
# Both arrangements run the same dualctx code paths; GPU_MAX_HW_QUEUES=16 for both (see README 2b).
umask 077
cd ~/vpower/pd || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib GPU_MAX_HW_QUEUES=16
M=~/models/qwen2.5-3b-gguf/qwen2.5-3b-instruct-q8_0.gguf
B=${B:-16}; L0=${L0:-512}; LP=${LP:-512}; tag=${TAG:-b}
sudo -n /usr/local/sbin/vp-gpuclk reset > /dev/null 2>&1
trap 'kill $DP 2>/dev/null; sudo -n /usr/local/sbin/vp-gpuclk reset > /dev/null 2>&1' EXIT
for rep in 1 2 3; do
  # prefill alone (separate process) -- reference for prefill slowdown
  ./dualctx $M $B $L0 $LP 10 ponly > data/mt_${tag}_palone_r$rep.txt 2>/dev/null
  # (1) dual context
  ./dualctx $M $B $L0 $LP 30 both > data/mt_${tag}_ctx_r$rep.txt 2>/dev/null
  # (2) dual process: decode process starts, prefill process joins once decode is READY + 10 s
  ./dualctx $M $B $L0 $LP 30 donly > data/mt_${tag}_procD_r$rep.txt 2>/dev/null & DP=$!
  until grep -q READY data/mt_${tag}_procD_r$rep.txt 2>/dev/null; do sleep 0.2; done
  sleep 10
  ./dualctx $M $B $L0 $LP 10 ponly > data/mt_${tag}_procP_r$rep.txt 2>/dev/null
  wait $DP; DP=""
  echo "$(date +%T) matched $tag rep $rep done" >> data/campaign.log
done
