source ~/vpower/pd/pdlib.sh
PORT=8095
srv_start solo0 q3b -c 49152 -np 16 -b 2048 -ub 512 -fa on -cb || exit 1
warm fixed:512:32 1 3
bench --wl fixed:2048:256 --mode closed --conc 1 --n 5 --seed 3 --tag rep1 --out $DATA/solo0_L2048_o256.jsonl
bench --wl fixed:512:512 --mode closed --conc 1 --n 5 --seed 3 --tag rep1 --out $DATA/solo0_L512_o512.jsonl
srv_stop
