source ~/vpower/pd/pdlib.sh
srv_start t3 q3b -c 49152 -np 16 -b 512 -ub 512 -fa on || exit 1
for rep in 1 2; do
BAN=none bench --wl fixed:512:512 --mode open --rate 2 --n 48 --seed 5 --out $DATA/t3_noban_$rep.jsonl
bench --wl fixed:512:512 --mode open --rate 2 --n 48 --seed 5 --out $DATA/t3_ban_$rep.jsonl
done
srv_stop
