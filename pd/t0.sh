source ~/vpower/pd/pdlib.sh
srv_start t0 q3b -c 16384 -np 1 -b 2048 -ub 512 -fa on || exit 1
bench --wl fixed:512:32 --mode closed --conc 1 --n 2 --out $DATA/t0.jsonl
srv_stop
