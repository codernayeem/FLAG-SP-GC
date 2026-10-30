#!/usr/bin/env bash
# tailor_v6 E4 step 1: which encoder carries face-voice information beyond gender and age?
# p024 member recipe (p2r1_fn_r100_clip_l12 config, SigLIP, s2 data, holdout, seeds 0-2) with ONE face encoder
# (voices fixed to the p024 set) or ONE voice encoder (faces fixed to facenet+arcface_r100+clip_vitl14).
# Then tailor_v6/e4_matched.py: CV EER on attribute-matched vs mismatched negatives. Starts after chain_e3.
cd "$(dirname "$0")/../.."
L=tailor_v6/runs/e4_probe.out
until grep -q "CHAIN_E3 DONE" tailor_v6/runs/chain_e3.out 2>/dev/null; do sleep 60; done
export TV_ROOT=tailor_v6 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6 PYTHONUNBUFFERED=1
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip")
V="[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
F="[facenet, arcface_r100, clip_vitl14]"
PY="nice -n 5 .venv/bin/python"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
for f in facenet arcface_r100 arcface_r50 adaface_ir101 vggface_fc7 senet50_vggface2 clip_vitl14 clip_vith14 farl_b16 siglip2_so400m dinov2_vitl14; do
  $PY -m tv2.run $C --name e4_f_$f --no-est --set "${S[@]}" "face=[$f]" "voice=$V" >> $L 2>&1
done
for v in wespeaker_r293 ecapa_sb wespeaker_r34 wavlm_sv aud24_l12 aud24_hidden vb2_samr100ft vb2_samr100 ecapa_org commonlanguage_lid; do
  $PY -m tv2.run $C --name e4_v_$v --no-est --set "${S[@]}" "face=$F" "voice=[$v]" >> $L 2>&1
done
$PY -m tv2.run $C --name e4_ref --no-est --set "${S[@]}" "face=$F" "voice=$V" >> $L 2>&1
$PY tailor_v6/e4_matched.py >> $L 2>&1
echo E4_PROBE DONE >> $L
