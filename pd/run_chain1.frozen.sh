until grep -q "cm_all done" ~/vpower/pd/data/campaign.log; do sleep 10; done
bash ~/vpower/pd/run_campaign.frozen.sh ~/vpower/pd/plan_scr_ab.txt
