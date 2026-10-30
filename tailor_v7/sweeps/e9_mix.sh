#!/usr/bin/env bash
# tailor_v7 E9 (2026-10-29, USER: "Go"): the real training mix. Batches draw 512 DISTINCT identities, so FLAG (70 ids)
# can never fill more than 70/512 = 13.7% of a batch: the configured 21% (late 32%) is really 11.4% (late 13.1%) and
# the rest spills to vox2dev (main) and sa/savb (late). E9 tests FLAG at its configured share and above (sampling with
# replacement: a FLAG id then appears ~1.5-3 times per batch with different random face/voice rows; SigLIP treats
# same-id pairs as positives) and FLAG below it.
#   e9_ref        p024 member recipe, rerun (noise check; logged ref 15.94 / 21.50)
#   e9_rep_ctrl   replacement, shares = today's REAL mix (isolates the replacement itself)
#   e9_rep        replacement, the configured shares (FLAG really 21% -> 32%)
#   e9_rep30      replacement, FLAG 0.30 main / 0.45 late
#   e9_rep_l50    replacement, configured main, FLAG 0.50 late
#   e9_lo10, e9_lo05   no replacement, FLAG 0.10 / 0.05 in both phases
# One head (p2r1_fn_r100_clip_l12, p024 settings), probe rule vs the ref. Log tailor_v7/runs/e9_mix.out.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e9_mix.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "face=[facenet, arcface_r100, clip_vitl14]"
   "model.loss=siglip")
O="mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1"
OL="mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
echo "$(date '+%F %T') E9 start" >> $L
run() { local n=$1 m=$2 l=$3; shift 3
  $PY -m tv2.run $C --name $n --set "${S[@]}" "train.shares={$m}" "train.late={from: 0.85, shares: {$l}}" "$@" >> $L 2>&1; }
run e9_ref "flag: 0.2, $O" "flag: 0.3, $OL"
run e9_rep_ctrl "flag: 0.114, mavv1: 0.049, vox2dev: 0.482, vox2test: 0.055, voxblink2: 0.061, sa: 0.115, savb: 0.124" \
  "flag: 0.131, mavv1: 0.056, vox2dev: 0.075, vox2test: 0.034, voxblink2: 0.037, sa: 0.303, savb: 0.364" train.replace=true
run e9_rep "flag: 0.2, $O" "flag: 0.3, $OL" train.replace=true
run e9_rep30 "flag: 0.3, $O" "flag: 0.45, $OL" train.replace=true
run e9_rep_l50 "flag: 0.2, $O" "flag: 0.5, $OL" train.replace=true
run e9_lo10 "flag: 0.1, $O" "flag: 0.1, $OL"
run e9_lo05 "flag: 0.05, $O" "flag: 0.05, $OL"
echo "$(date '+%F %T') E9 DONE" >> $L
