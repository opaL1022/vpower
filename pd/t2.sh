source ~/vpower/pd/pdlib.sh
srv_start t2 q3b -c 49152 -np 16 -b 2048 -ub 512 -fa on || exit 1
bench --wl fixed:512:512 --mode open --rate 2 --n 24 --seed 1 --out $DATA/t2.jsonl
srv_stop
