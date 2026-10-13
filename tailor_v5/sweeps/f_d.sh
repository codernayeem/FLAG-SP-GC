#!/usr/bin/env bash
# tailor_v5 D final: the p022 recipe (fam6_add100ft members, age cue on English lists only) + the D winner's settings
# in every member. bash tailor_v5/sweeps/f_d.sh <tag> <file with one --set entry per line>
# Holdout members -> family CV; all-identity members -> family EST. Compare p022: holdout fam6_add100ft CV 15.98,
# full family estimator 20.65 (with the English-only age cue).
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v5 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
T=$1
mapfile -t X < "$2"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "score.age_agree.langs=[English]" "${X[@]}")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}"; done
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}"; done
L=$(for m in $M; do printf "%s_$T," $m; done); L=${L%,}
$PY -m tv2.family fam6_$T --ng $L --g $L
L=$(for m in $M; do printf "%s_${T}_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_${T}_full --ng $L --g $L
echo F_D DONE
