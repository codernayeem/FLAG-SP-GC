#!/usr/bin/env bash
# tailor_v7 E7 stage 1 (2026-10-27, USER: "a full study of ReDimNet v1"): ReDimNet M (redimnet_m, already extracted)
# used in other ways than the E6 add-probe. Head training only, one GPU process. Plan + rules: tailor_v7/NOTES.md E7.
#   a) swap probes: one head (E4/E6 probe recipe), redimnet_m REPLACES one of the five p024 voice encoders (5 runs).
#      Compare ref 15.94 / 21.50 (one head). Probe rule: CV >= 0.2 better, EST not worse by > 0.35.
#   b) family g_rd: redimnet_m ADDED to every p024 member's voice set (holdout + full), like g_pe.
#   c) mixes (no training): p024 + g_rd (8 members), p024 + g_pe + g_rd (12 members).
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e7_stage1.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6 PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip")
VOICES=(wespeaker_r293 ecapa_sb wespeaker_r34 aud24_l12 vb2_samr100ft)
F="facenet, arcface_r100, clip_vitl14"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml

echo "$(date '+%F %T') E7 stage 1 start" >> $L
# a) swap probes
names=()
for drop in "${VOICES[@]}"; do
  V=$(printf "%s, " "${VOICES[@]/$drop/redimnet_m}"); V=${V%, }
  $PY -m tv2.run $C --name e7_swap_$drop --set "${S[@]}" "face=[$F]" "voice=[$V]" >> $L 2>&1
  names+=(e7_swap_$drop)
done
E4_OUT=tailor_v7/analysis/e7_swap_matched.md $PY tailor_v6/e4_matched.py e4_ref "${names[@]}" >> $L 2>&1
echo "$(date '+%F %T') E7 swap probes done" >> $L

# b) family g_rd: f_g.sh with the extra encoder on the voice side
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
VA="wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft, redimnet_m"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_rd --set "${S[@]}" "face=[${FACE[$m]}]" "voice=[$VA]" >> $L 2>&1; done
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_rd_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}]" "voice=[$VA]" >> $L 2>&1; done
H=$(for m in $M; do printf "%s_g_rd," $m; done); H=${H%,}
$PY -m tv2.family fam6_g_rd --ng $H --g $H >> $L 2>&1
H=$(for m in $M; do printf "%s_g_rd_full," $m; done); H=${H%,}
$PY -m tv2.family fam6_g_rd_full --ng $H --g $H >> $L 2>&1
echo "$(date '+%F %T') E7 family g_rd done" >> $L

# c) mixes, from symlinked member runs (tailor_v7/x8/runs already holds e_s2 and g_pe)
for d in tailor_v7/runs/*_p2r1_*_g_rd tailor_v7/runs/*_p2r1_*_g_rd_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
mix() {  # name, then member tags
  local n=$1; shift; local h="" f=""
  for m in $M; do for t in "$@"; do h+="${m}_$t,"; f+="${m}_${t}_full,"; done; done
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n --ng ${h%,} --g ${h%,} >> $L 2>&1
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family ${n}_full --ng ${f%,} --g ${f%,} >> $L 2>&1
}
mix fam8_rd_mix e_s2 g_rd
mix fam12_pe_rd_mix e_s2 g_pe g_rd
echo "$(date '+%F %T') E7 STAGE1 DONE" >> $L
