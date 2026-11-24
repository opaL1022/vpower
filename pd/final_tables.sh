#!/bin/bash
# final_tables.sh -- score every grid arm with SCOREBOARD v1 and write markdown tables (run on mini, after all runs)
cd ~/vpower/pd || exit 1
SA="data/solo_np16_b2048_ub2048_*.jsonl"     # (a) thresholds: strongest goodput baseline of (a)
SB="data/solo_np32_b512_ub512_*.jsonl"       # (b)/(c) thresholds: strongest baseline of (b)
score() {  # score <name> <solo glob> <runs glob>
  python3 pdscore.py --solo $2 --runs $3 --json data/score_$1.json --quiet 2>/dev/null
  python3 mktables.py grid data/score_$1.json > data/table_$1.md
}
score grid_a_np16_b2048_ub2048 "$SA" "data/grid_a_np16_b2048_ub2048_*.jsonl"
score grid_a_np8_b512_ub512    "$SA" "data/grid_a_np8_b512_ub512_*.jsonl"
score grid_a_np8_b2048_ub512   "$SA" "data/grid_a_np8_b2048_ub512_*.jsonl"
score grid_b_np32_b512_ub512   "$SB" "data/grid_b_np32_b512_ub512_*.jsonl"
score grid_b_np16_b256_ub256   "$SB" "data/grid_b_np16_b256_ub256_*.jsonl"
score grid_c_np32_b512_ub512   "$SB" "data/grid_c_np32_b512_ub512_*.jsonl"
score diag_c                   "$SB" "data/diag_c_*.jsonl"
python3 pdref.py conc data/grid_a_np16_b2048_ub2048_r0.3*_rep1.jsonl data/grid_b_np32_b512_ub512_r0.5_rep1.jsonl data/grid_b_np32_b512_ub512_r0.65_rep1.jsonl > data/conc_grid.txt
echo done
