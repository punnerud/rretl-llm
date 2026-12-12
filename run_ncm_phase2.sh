#!/bin/bash
cd /home/morten/modell2
L=/mnt/HC_Volume_106406885/modell2/logs
P=.venv/bin/python
$P ncm_sudoku.py tok --amp 0 --seed 0 --minutes 15 > $L/ncm_tokh_ste_s0.log 2>&1
$P ncm_sudoku.py tok --amp 0.184 --seed 0 --minutes 15 > $L/ncm_tokh_rfs_s0.log 2>&1
$P ncm_sudoku.py gen --tok tok_hybrid_A0.0_allk_s0 --seed 0 --minutes 30 > $L/ncm_gen_ste_s0.log 2>&1
$P ncm_sudoku.py gen --tok tok_hybrid_A0.184_allk_s0 --seed 0 --minutes 30 > $L/ncm_gen_rfs_s0.log 2>&1
echo PHASE2_DONE > $L/ncm_phase2.done
