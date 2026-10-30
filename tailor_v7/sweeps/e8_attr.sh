#!/usr/bin/env bash
# tailor_v7 E8 (2026-10-28, USER: "Do 3"): tailor_v5 C1 (attribute-matched negatives; NEGATIVE on the p022 features)
# repeated on the current best features: p024 member p2r1_fn_r100_clip_l12 + PE-Core L face + r34 -> ReDimNet2 B6
# (= run p2r1_fn_r100_clip_l12_g_pe_r2s of E7 stage 3b: CV 15.13, EST 20.86; one head, holdout).
# C1 concluded that the matched-negative EER is limited by the features, not the loss; B6 and PE-Core carry more
# information beyond gender and age, so the same loss options may now find something.
# One head per variant, SigLIP main loss as in p024. Rule: probe rule vs the ref (CV >= 0.2 better, EST not worse by
# > 0.35); matched-negative EERs in analysis/e8_matched.md. Log tailor_v7/runs/e8_attr.out.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e8_attr.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6 PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, redimnet2_b6, aud24_l12, vb2_samr100ft]"
   "face=[facenet, arcface_r100, clip_vitl14, pe_core_l14]"
   "model.loss=siglip")
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
REF=p2r1_fn_r100_clip_l12_g_pe_r2s
echo "$(date '+%F %T') E8 start" >> $L
run() { local n=$1; shift; $PY -m tv2.run $C --name $n --set "${S[@]}" "$@" >> $L 2>&1; }
run e8_wg03 "model.w_wg=0.3"
run e8_an03_b5 "train.attr_neg={w: 0.3, band: 5}"
run e8_an10_b5 "train.attr_neg={w: 1.0, band: 5}"
run e8_ab25_b5 "train.attr_batches={p: 0.25, band: 5}"
run e8_ab25_an03 "train.attr_batches={p: 0.25, band: 5}" "train.attr_neg={w: 0.3, band: 5}"
E4_OUT=tailor_v7/analysis/e8_matched.md $PY tailor_v6/e4_matched.py $REF e8_wg03 e8_an03_b5 e8_an10_b5 e8_ab25_b5 e8_ab25_an03 >> $L 2>&1
echo "$(date '+%F %T') E8 DONE" >> $L
