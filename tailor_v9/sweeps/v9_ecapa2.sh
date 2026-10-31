#!/usr/bin/env bash
# tailor_v9 step 3 (2026-10-30, USER: "Try ECAPA2"): ECAPA2 voice encoder (pass vgen6, tailor_v0/tailor/voice_ecapa2.py,
# at most 2 segments per clip, ~12.5 h), then fixed in advance:
#   probes, one head (E6 ref 15.94 / 21.50): ECAPA2 alone (faces ref), ref + ECAPA2, ECAPA2 replacing ecapa_sb
#   members v_ec (p024 members + ecapa2 in the voice set) and v_ecg (p026's PE-Core G members + ecapa2), holdout + full
#   families vs p026 (holdout CV 15.30 / full estimator 20.61): fam8_ec (v_ec + v_ecg = p026 with ECAPA2 everywhere),
#   fam16_ec (p026's 8 + the 8 new). Rule: both better, estimator gap > 0.35 to replace; less = upload candidate.
# Resumable (parts skip done items). Log tailor_v9/runs/v9_ecapa2.out, extraction tailor_v9/runs/extract_vgen6.log.
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_ecapa2.out
X=tailor_v9/runs/extract_vgen6.log
echo "$(date '+%F %T') ECAPA2 start" >> $L
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_voices train_shift; do
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass vgen6 --workers 8 >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_vgen6 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') vgen6 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') ECAPA2 STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') VGEN6 DONE" >> $L

export TV_ROOT=tailor_v9 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
V="wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft"
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip")
F="facenet, arcface_r100, clip_vitl14"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
$PY -m tv2.run $C --name e9e_v --set "${S[@]}" "face=[$F]" "voice=[ecapa2]" >> $L 2>&1
$PY -m tv2.run $C --name e9e_vadd --set "${S[@]}" "face=[$F]" "voice=[$V, ecapa2]" >> $L 2>&1
$PY -m tv2.run $C --name e9e_vswap --set "${S[@]}" "face=[$F]" "voice=[wespeaker_r293, ecapa2, wespeaker_r34, aud24_l12, vb2_samr100ft]" >> $L 2>&1
echo "$(date '+%F %T') ECAPA2 probes done" >> $L

declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for T in v_ec v_ecg; do
  A=""; [ $T = v_ecg ] && A=", pe_core_g14"
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}" "face=[${FACE[$m]}$A]" "voice=[$V, ecapa2]" >> $L 2>&1; done
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}$A]" "voice=[$V, ecapa2]" >> $L 2>&1; done
done
for d in tailor_v9/runs/*_p2r1_*_v_ec tailor_v9/runs/*_p2r1_*_v_ec_full tailor_v9/runs/*_p2r1_*_v_ecg tailor_v9/runs/*_p2r1_*_v_ecg_full; do
  ln -sfn "$PWD/$d" tailor_v7/x8/runs/
done
echo "$(date '+%F %T') ECAPA2 members done" >> $L
lst() {  # suffix ("" or _full), then tags
  local s=$1; shift; local h="" m t
  for m in $M; do for t in "$@"; do h+="${m}_$t$s,"; done; done
  echo ${h%,}
}
for s in "" _full; do
  for f in "fam8_ec:v_ec v_ecg" "fam16_ec:e_s2 g_peg v_ec v_ecg"; do
    n=${f%%:*}; t=${f#*:}
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n$s --ng $(lst "$s" $t) --g $(lst "$s" $t) >> $L 2>&1
  done
done
echo "$(date '+%F %T') ECAPA2 DONE" >> $L
