#!/usr/bin/env bash
# tailor_v7 E7 stage 3 (2026-10-27, USER: "Go ReDimNet2"; stage 2 = other v1 checkpoints skipped after stage 1).
# ReDimNet2 B6 lm vb2+vox2_v0 (redimnet2_b6, pass vgen5), then the stage-1 tests with it. One GPU process at a time.
#   0) extraction, every voice source of E6 vgen4 (~10 h; B6 7.8 ms per 3 s segment vs 5.7 for v1 M)
#   a) probes (one head, ref 15.94 / 21.50): alone (faces = ref), added to the 5 p024 voices, swap for each of the 5
#   b) family g_r2: redimnet2_b6 added to every p024 member (holdout + full); rule vs p024 15.64 / 21.00
#   c) mixes fam8_r2_mix (p024 + g_r2), fam12_pe_r2_mix (p024 + g_pe + g_r2); rule vs p025 15.44 / 20.80
# Plan and rules: tailor_v7/NOTES.md E7. Resumable: extraction parts skip done items.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e7_stage3.out
echo "$(date '+%F %T') E7 stage 3 start" >> $L

export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
for s in lists_devdry challenge mavv1 mavv2 mavv3 vox1test vox2test nym_aug_voices train_shift voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  # resume: finalized sources are skipped (rebuilding their manifests from E: is slow)
  [ -e tailor_data/features/$s/redimnet2_b6/index.parquet ] && { echo "$(date '+%F %T') vgen5 $s already finalized" >> $L; continue; }
  nice -n 10 .venv/bin/python -m tailor.extract $s --pass vgen5 --workers 6 >> $L 2>&1 \
    && nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_vgen5 >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') vgen5 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "E7 STAGE3 STOPPED (extraction $s)" >> $L; exit 1; }
done
echo "$(date '+%F %T') VGEN5 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip")
E=redimnet2_b6
VOICES=(wespeaker_r293 ecapa_sb wespeaker_r34 aud24_l12 vb2_samr100ft)
V=$(printf "%s, " "${VOICES[@]}"); V=${V%, }
F="facenet, arcface_r100, clip_vitl14"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml

# a) probes
$PY -m tv2.run $C --name e7_v_$E --set "${S[@]}" "face=[$F]" "voice=[$E]" >> $L 2>&1
$PY -m tv2.run $C --name e7_vadd_$E --set "${S[@]}" "face=[$F]" "voice=[$V, $E]" >> $L 2>&1
names=(e7_v_$E e7_vadd_$E)
for drop in "${VOICES[@]}"; do
  W=$(printf "%s, " "${VOICES[@]/$drop/$E}"); W=${W%, }
  $PY -m tv2.run $C --name e7_r2swap_$drop --set "${S[@]}" "face=[$F]" "voice=[$W]" >> $L 2>&1
  names+=(e7_r2swap_$drop)
done
E4_OUT=tailor_v7/analysis/e7_r2_matched.md $PY tailor_v6/e4_matched.py e4_ref e6_v_redimnet_m "${names[@]}" >> $L 2>&1
echo "$(date '+%F %T') E7 r2 probes done" >> $L

# b) family g_r2
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_r2 --set "${S[@]}" "face=[${FACE[$m]}]" "voice=[$V, $E]" >> $L 2>&1; done
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_g_r2_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}]" "voice=[$V, $E]" >> $L 2>&1; done
H=$(for m in $M; do printf "%s_g_r2," $m; done); H=${H%,}
$PY -m tv2.family fam6_g_r2 --ng $H --g $H >> $L 2>&1
H=$(for m in $M; do printf "%s_g_r2_full," $m; done); H=${H%,}
$PY -m tv2.family fam6_g_r2_full --ng $H --g $H >> $L 2>&1
echo "$(date '+%F %T') E7 family g_r2 done" >> $L

# c) mixes, from symlinked member runs (tailor_v7/x8/runs holds e_s2, g_pe, g_rd)
for d in tailor_v7/runs/*_p2r1_*_g_r2 tailor_v7/runs/*_p2r1_*_g_r2_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
mix() {  # name, then member tags
  local n=$1; shift; local h="" f=""
  for m in $M; do for t in "$@"; do h+="${m}_$t,"; f+="${m}_${t}_full,"; done; done
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n --ng ${h%,} --g ${h%,} >> $L 2>&1
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family ${n}_full --ng ${f%,} --g ${f%,} >> $L 2>&1
}
mix fam8_r2_mix e_s2 g_r2
mix fam12_pe_r2_mix e_s2 g_pe g_r2
echo "$(date '+%F %T') E7 STAGE3 DONE" >> $L
