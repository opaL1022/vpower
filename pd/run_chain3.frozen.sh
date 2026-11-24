until grep -q "plan /home/<user>/vpower/pd/plan_scr_ab.txt done" ~/vpower/pd/data/campaign.log; do sleep 15; done
bash ~/vpower/pd/run_campaign.frozen.sh ~/vpower/pd/plan2.txt
