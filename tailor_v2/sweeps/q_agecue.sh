#!/usr/bin/env bash
# 2026-10-09: learned voice age (ridge on voice embeddings -> face age, training rows) in the age cue, rescoring the
# saved models of p2r1_fn_r100_clip_l12_vb2 (no retraining). Baseline rescore first (must reproduce the run).
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
R="nice -n 5 .venv/bin/python -m tv2.rescore p2r1_fn_r100_clip_l12_vb2"
$R age_base
$R age_ridge_w06 --set score.age_agree.voice=ridge
$R age_ridge_w10 --set score.age_agree.voice=ridge score.age_agree.w=0.10
$R age_ridge_w15 --set score.age_agree.voice=ridge score.age_agree.w=0.15
echo QUEUE DONE
