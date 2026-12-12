#!/bin/bash
cd /home/morten/modell2
L=/mnt/HC_Volume_106406885/modell2/logs
P=.venv/bin/python
$P ncm_sudoku.py tok --amp 0 --seed 0 --minutes 12 > $L/ncm_tok_ste_s0.log 2>&1
$P ncm_sudoku.py tok --amp 0.184 --seed 0 --minutes 12 > $L/ncm_tok_rfs_s0.log 2>&1
$P ncm_sudoku.py ar --seed 0 --minutes 30 > $L/ncm_ar_s0.log 2>&1
$P ncm_sudoku.py flat --seed 0 --minutes 30 > $L/ncm_flat_s0.log 2>&1
echo PHASE1_DONE > $L/ncm_phase1.done
