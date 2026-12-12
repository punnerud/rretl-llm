#!/bin/bash
cd /home/morten/modell2
L=/mnt/HC_Volume_106406885/modell2/logs
P=.venv/bin/python
while [ ! -f $L/ncm_phase2.done ]; do sleep 30; done
$P ncm_sudoku.py gen --final digits --tok tok_hybrid_A0.0_allk_s0 --seed 0 --minutes 30 > $L/ncm_gend_ste_s0.log 2>&1
$P ncm_sudoku.py gen --final digits --tok tok_hybrid_A0.184_allk_s0 --seed 0 --minutes 30 > $L/ncm_gend_rfs_s0.log 2>&1
echo PHASE3_DONE > $L/ncm_phase3.done
