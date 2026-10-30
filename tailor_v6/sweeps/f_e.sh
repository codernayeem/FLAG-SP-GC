#!/usr/bin/env bash
# tailor_v6: the p024 recipe (p023 = fam6_d1: 4 members, SigLIP loss, no MAV v3, vb2_samr100ft; age cue on ALL lists,
# no language switch, USER DECISION 2026-10-25) + extra settings. bash tailor_v6/sweeps/f_e.sh <tag> <voice rows> <face rows> [file]
# <voice rows>/<face rows>: VoxBlink2 rows_snapshot (p024 = s2: 32326 / 32569). [file]: one --set entry per line.
# Holdout members -> family CV; all-identity members -> family EST. Compare p024: CV 15.64, EST 21.00.
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v6 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
T=$1
X=()
[ -n "$4" ] && mapfile -t X < "$4"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: $2, face: $3}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip" "${X[@]}")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}"; done
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}"; done
L=$(for m in $M; do printf "%s_$T," $m; done); L=${L%,}
$PY -m tv2.family fam6_$T --ng $L --g $L
L=$(for m in $M; do printf "%s_${T}_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_${T}_full --ng $L --g $L
echo F_E $T DONE
