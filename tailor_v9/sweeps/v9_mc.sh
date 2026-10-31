#!/usr/bin/env bash
# tailor_v9 step 4 (2026-10-31, USER: "go tailor_v9 & start working on MetaCLIP2"; lead from ground_v0/LOOKBACK.md:
# g_pemc holdout family 16.64 vs g_pe 17.33 on the new dev estimator, full 16.94 vs 17.15). Fixed in advance:
#   1. families from EXISTING members (no training): fam8_pemc_mix (e_s2 + g_pemc), fam12_peg_pemc (e_s2 + g_peg +
#      g_pemc), fam8_peg_pemc (g_peg + g_pemc); holdout and full
#   2. members g_pegmc (p024 recipe + pe_core_g14 + metaclip2_vith14), holdout + full; families fam8_pegmc
#      (e_s2 + g_pegmc), fam12_pegmc (e_s2 + g_peg + g_pegmc), fam16_mc (e_s2 + g_peg + g_pemc + g_pegmc)
#   Rule vs p026 (holdout CV 15.30 / full NEW estimator 17.06, ground_truth_v0/new): CV better and new estimator better
#   by > 0.3 = replacement; both better by less = upload candidate. Old estimator logged as before.
# Log tailor_v9/runs/v9_mc.out; table: python tailor_v9/mc_table.py
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_mc.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
lst() {  # suffix ("" or _full), then tags
  local s=$1; shift; local h="" m t
  for m in $M; do for t in "$@"; do h+="${m}_$t$s,"; done; done
  echo ${h%,}
}
fam() {  # name tags...
  local n=$1; shift
  for s in "" _full; do
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family ${n}$s --ng "$(lst "$s" "$@")" --g "$(lst "$s" "$@")" >> $L 2>&1
  done
}
echo "$(date '+%F %T') v9_mc start" >> $L
for d in tailor_v7/runs/*_p2r1_*_g_pemc tailor_v7/runs/*_p2r1_*_g_pemc_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
fam fam8_pemc_mix e_s2 g_pemc
fam fam12_peg_pemc e_s2 g_peg g_pemc
fam fam8_peg_pemc g_peg g_pemc
echo "$(date '+%F %T') step 1 done" >> $L

I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip")
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
A="pe_core_g14, metaclip2_vith14"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_pegmc --set "${S[@]}" "face=[${FACE[$m]}, $A]" >> $L 2>&1; done
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_pegmc_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}, $A]" >> $L 2>&1; done
for d in tailor_v7/runs/*_p2r1_*_g_pegmc tailor_v7/runs/*_p2r1_*_g_pegmc_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') step 2 members done" >> $L
fam fam8_pegmc e_s2 g_pegmc
fam fam12_pegmc e_s2 g_peg g_pegmc
fam fam16_mc e_s2 g_peg g_pemc g_pegmc
echo "$(date '+%F %T') v9_mc DONE" >> $L
