#!/usr/bin/env bash
# tailor_v6 E4 step 2: E4 step 1 ranks semantic image encoders (FaRL, CLIP-L, SENet50-VGGFace2) above face-ID encoders
# (ArcFace, AdaFace, FaceNet) on attribute-matched negatives. Test face sets built from them, probe level (one head,
# p024 recipe, s2, holdout, seeds 0-2; ref e4_ref = facenet + arcface_r100 + clip_vitl14, CV 15.94).
# Rule (fixed before the run): a set goes on to a full family only if CV improves by >= 0.2 and its single-head
# estimator is not worse by more than 0.35.
cd "$(dirname "$0")/../.."
L=tailor_v6/runs/e4b_faces.out
export TV_ROOT=tailor_v6 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6 PYTHONUNBUFFERED=1
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip" "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]")
PY="nice -n 5 .venv/bin/python"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
$PY -m tv2.run $C --name e4b_ref --set "${S[@]}" "face=[facenet, arcface_r100, clip_vitl14]" >> $L 2>&1
$PY -m tv2.run $C --name e4b_farl_clip --set "${S[@]}" "face=[farl_b16, clip_vitl14]" >> $L 2>&1
$PY -m tv2.run $C --name e4b_sem3 --set "${S[@]}" "face=[clip_vitl14, farl_b16, senet50_vggface2]" >> $L 2>&1
$PY -m tv2.run $C --name e4b_ref_farl --set "${S[@]}" "face=[facenet, arcface_r100, clip_vitl14, farl_b16]" >> $L 2>&1
$PY -m tv2.run $C --name e4b_fn_sem3 --set "${S[@]}" "face=[facenet, clip_vitl14, farl_b16, senet50_vggface2]" >> $L 2>&1
$PY tailor_v6/e4_matched.py e4b_ref e4b_farl_clip e4b_sem3 e4b_ref_farl e4b_fn_sem3 >> $L 2>&1
echo E4B DONE >> $L
