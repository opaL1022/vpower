#!/bin/bash
# tmux view for the demo video: native SGLang server logs, bench_serving result tables, nvidia-smi dmon.
# Runs on the login node; reads the job's files on the shared /work. Paths and the account never reach the screen.
W=/work/$USER/vpd/work; O=$W/out
srv() { until cd $O/$1_d 2>/dev/null; do sleep 2; done
  tail -F -n ${N:-0} server.log 2>/dev/null | grep --line-buffered -E "Prefill batch|Decode batch" | grep --line-buffered -v "$USER" |
    sed -u -E 's/^\[[0-9-]+ ([0-9:]+)\]/\1/; s/, (#cached-token|token usage|#pending-token|cuda graph|#token|accept rate|input throughput|#new-seq)[^,]*//g'; }
bch() { until cd $O/$1_d 2>/dev/null; do sleep 2; done
  tail -F -n ${N:-0} $1.warm.bench.log $1.solo.bench.log $1.r8.bench.log $1.r9.5.bench.log $1.r11.bench.log 2>/dev/null |
    grep --line-buffered -E "^==>|Traffic request rate|Successful requests|Output token throughput|Median TTFT|Median TPOT|P99 ITL" | grep --line-buffered -v "$USER"; }
stm() { touch $W/stream_$1.log 2>/dev/null; tail -F -s 0.05 -n ${N:-0} $W/stream_$1.log 2>/dev/null; }
dmn() { tail -F -n 0 $W/dmon.log 2>/dev/null | awk '/^#/{next} {if($2==0){t=$1;s0=$6;p0=$3} else {printf "%s    GPU0 B0：SM %3d%%  %3d W        GPU1 L4S：SM %3d%%  %3d W\n", t, s0, p0, $6, $3; fflush()}}'; }
export -f srv bch dmn stm; export O W N
S=vpdemo
tmux kill-session -t $S 2>/dev/null
a=$(tmux new-session -d -s $S -P -F '#{pane_id}' "bash -c 'stm B0'")
tmux set -t $S window-size latest; tmux set -t $S pane-border-status top; tmux set -t $S pane-border-format ' #{pane_title} '
tmux set -t $S status off; tmux set -t $S pane-border-style fg=colour240; tmux set -t $S pane-active-border-style fg=colour240
b=$(tmux split-window -h -t $a -P -F '#{pane_id}' "bash -c 'stm L4S'")
c=$(tmux split-window -v -l 62% -t $a -P -F '#{pane_id}' "bash -c 'srv B0'")
d=$(tmux split-window -v -l 62% -t $b -P -F '#{pane_id}' "bash -c 'srv L4S'")
e=$(tmux split-window -v -l 55% -t $c -P -F '#{pane_id}' "bash -c 'bch B0'")
f=$(tmux split-window -v -l 55% -t $d -P -F '#{pane_id}' "bash -c 'bch L4S'")
g=$(tmux split-window -v -f -l 5 -t $a -P -F '#{pane_id}' "bash -c dmn")
tmux select-pane -t $a -T 'B0 · SGLang 原版 · 同一個請求的串流輸出'; tmux select-pane -t $b -T 'L4S · 我們 · 同一個請求的串流輸出'
tmux select-pane -t $c -T 'B0 · server log'; tmux select-pane -t $d -T 'L4S · server log'
tmux select-pane -t $e -T 'B0 · bench_serving'; tmux select-pane -t $f -T 'L4S · bench_serving'
tmux select-pane -t $g -T 'nvidia-smi dmon'
tmux attach -t $S
