#!/bin/bash
# chain.sh <plan1> [plan2 ...] -- run plans one after another with the frozen campaign script (run_campaign_pd.frozen.sh)
cd ~/vpower/pd || exit 1
for p in "$@"; do ./run_campaign_pd.frozen.sh $p; done
