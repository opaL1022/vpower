#!/bin/bash
# chain_art.sh <plan1> [plan2 ...] -- run plans in order with the frozen campaign script; stop at the first PAUSE exit.
cd ~/vpower/pd || exit 1
for p in "$@"; do ./run_campaign_art.frozen.sh $p || exit $?; done
