for rep in 1 2; do
  bash ~/vpower/pd/run_cumask.frozen.sh nomask none none $rep
  bash ~/vpower/pd/run_cumask.frozen.sh p24d16 0:0-23 0:24-39 $rep
  bash ~/vpower/pd/run_cumask.frozen.sh p20d20 0:0-19 0:20-39 $rep
done
echo "$(date +%T) cm_all done" >> ~/vpower/pd/data/campaign.log
bash ~/vpower/pd/run_campaign.frozen.sh ~/vpower/pd/plan_scr_ab.txt
