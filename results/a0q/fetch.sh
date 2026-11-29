#!/bin/bash
# copy finished A0/A1 job dirs (<TAG>_<jobid>) + their .out into results/a0/ (skips dirs already fetched and running jobs)
D=/home/<user>/Documents/vpower/results/a0; mkdir -p $D
running=$(ssh nano4 'squeue -h -u $USER -o %i' | tr '\n' ' ')
for d in $(ssh nano4 'cd /work/$USER/vp; ls -d a0[ab][12]_*/ a0t[ab][12]_*/ a0tm[ab][12]_*/ a0gid_*/ a0gcx_*/ a0pgid_*/ a0h[abc][12x]_*/ a0cfg[12]_*/ a0gfix_*/ a0i*_*/ a0p5*_*/ a0cc*_*/ a0s40*_*/ a0ov*_*/ a0k*_*/ a0tt*_*/ a0sg*_*/ a0ps*_*/ a0pt*_*/ a0p6*_*/ a0pw*_*/ a0pf*_*/ a0z*_*/ a0t*_*/ a0mech*_*/ a0pc*_*/ a0gil*_*/ a0gf*_*/ a0sp*_*/ a0s2*_*/ a0s3*_*/ a0eg*_*/ a0pe*_*/ a0pf2*_*/ a0tr*_*/ a0no*_*/ a0lp*_*/ a0rs*_*/ a0s[da]*_*/ a0t[da]*_*/ a0q[0-9]*_*/ a0v*_*/ a0nd*_*/ a0gg*_*/ a0dt*_*/ a0dy*_*/ a0pr*_*/ a0ps2*_*/ a0pq*_*/ a0t3*_*/ a0pp*_*/ xint*_*/ c[0-9]*_*/ a0fe*_*/ npd*_*/ e[0-9]*_*/ df[0-9]*_*/ h[0-9]*_*/ j[0-9]*_*/ ck*_*/ qa*_*/ f4*_*/ ad*_*/ a2*_*/ a3*_*/ a4*_*/ a5*_*/ fp*_*/ fq*_*/ fr*_*/ fs*_*/ ft*_*/ fu*_*/ fw*_*/ fy*_*/ fz*_*/ fz2*_*/ fg*_*/ fn*_*/ fo*_*/ fx*_*/ xub*_*/ a0p5b*_*/ a0p5c*_*/ a0j*_*/ a0r[abc][12]_*/ a0g[abc][12]_*/ a0id_*/ a8*/ pq[a-z]_*/ mt_*/ x[12]_*/ 2>/dev/null | tr -d /'); do
  j=${d#*_}; jid=${j%%_*}   # packed arms: <TAG>_<job>_g<i> -> out file pk_<job>_g<i>.out
  case " $running " in *" $jid "*) continue;; esac
  [ -e $D/$d/.done ] && continue
  mkdir -p $D/$d
  scp -O -q "nano4:/work/<user>/vp/$d/*.json" "nano4:/work/<user>/vp/$d/*.jsonl" "nano4:/work/<user>/vp/$d/*.log" $D/$d/ 2>/dev/null; scp -O -q "nano4:/work/<user>/vp/$d/*.csv" $D/$d/ 2>/dev/null
  scp -O -q "nano4:/work/<user>/vp/*_$j.out" $D/$d/ 2>/dev/null
  touch $D/$d/.done; echo "fetched $d"
done
