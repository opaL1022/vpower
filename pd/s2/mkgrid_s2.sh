#!/bin/bash
# mkgrid_s2.sh <rep> -- stage-2 scoring grid for one repetition (arms interleaved: all rates of an arm, then the next arm).
# Rate grids chosen from the screening (s2scr_table_*.md) so that every arm's lowest rate passes and highest fails.
rep=$1
M="python3 $(dirname $0)/mkplan_s2.py"
$M grid a 1.0,1.2,1.4,1.6,1.8 300 $rep np16_b2048_ub2048
$M grid a 1.0,1.2,1.4,1.6 300 $rep np16_b1024_ub1024
$M grid a 0.4,0.6,0.8,1.0,1.2,1.4 300 $rep pd
$M grid b 1.2,1.4,1.6,1.8,2.0 300 $rep np32_b1024_ub1024
$M grid b 1.2,1.6,2.0,2.4,2.8,3.2 300 $rep pd
$M grid d 1.0,1.2,1.4,1.6,1.8 300 $rep np32_b2048_ub2048
$M grid d 1.0,1.2,1.4,1.6 300 $rep np16_b1024_ub1024
$M grid d 0.4,0.6,0.8,1.0,1.2,1.4,1.6 300 $rep pd
