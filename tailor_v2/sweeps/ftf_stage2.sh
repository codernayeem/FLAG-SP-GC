#!/usr/bin/env bash
# Phase 4 face side, stage 2 (LP-FT from the frozen twin tailor_v2/runs/20261008T193019Z_ftf_twin); sequential, one GPU job at a time
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
R="nice -n 5 .venv/bin/python -m tv2.ft_face run tailor_v2/configs/ft_facenet.yaml"
S2="ft.init=tailor_v2/runs/20261008T193019Z_ftf_twin train.steps=1500 train.warmup=100 ft.head_lr=1e-4 ft.wise=[0.5,1.0]"
$R --name ftf_b8 --set $S2 ft.train=block8 ft.lr=1e-5
$R --name ftf_b8_hi --set $S2 ft.train=block8 ft.lr=1e-4
$R --name ftf_r32_reg --set $S2 ft.train=r3_2 ft.lr=3e-5 ft.l2sp=0.1 ft.distill=1.0
$R --name ftf_joint --set ft.train=block8 ft.lr=1e-5
echo SWEEP DONE
