#!/usr/bin/env bash
# tailor_v8 E2 (2026-10-29, USER: "continue on full force"): PE-Core G/14 face encoder (pass fgen4, 336 px), fixed in advance:
#   1. fgen4 for every face source in the rows table (needed sources first; mavv2/mavv3/nym_aug_faces last: they are in
#      the bank although unused in batches). Resumable: parts skip done items. ~748k faces, ~11-12 h at ~18 faces/s.
#   2. probes, one head (tailor_v7 E6 recipe; compare ref 15.94 / 21.50, ref + PE-Core L 15.62 / 21.18):
#      e8g_f_g (G alone), e8g_fadd_g (ref + G), e8g_fadd_lg (ref + L + G)
#   3. members tagged g_peg (+ pe_core_g14) and g_pelg (+ pe_core_l14, pe_core_g14) on the p024 recipe, holdout + full
#   4. families vs p025 (= fam8 e_s2 + g_pe; holdout CV 15.44, full EST 20.80): fam8_peg (e_s2 + g_peg),
#      fam8_lg (g_pe + g_peg), fam12_peg (e_s2 + g_pe + g_peg), fam8_pelg (e_s2 + g_pelg).
#      Rule: CV and EST both better, EST gap > 0.35 to replace; both better by less = upload candidate.
# Log tailor_v8/runs/v8_peg.out (extraction detail in tailor_v8/runs/extract_fgen4.log).
cd "$(dirname "$0")/../.."
L=tailor_v8/runs/v8_peg.out
X=tailor_v8/runs/extract_fgen4.log
echo "$(date '+%F %T') E2 start" >> $L
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_faces; do
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen4 --workers 6 >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen4 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen4 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') E2 STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') FGEN4 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip")
F="facenet, arcface_r100, clip_vitl14"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
$PY -m tv2.run $C --name e8g_f_g --set "${S[@]}" "face=[pe_core_g14]" >> $L 2>&1
$PY -m tv2.run $C --name e8g_fadd_g --set "${S[@]}" "face=[$F, pe_core_g14]" >> $L 2>&1
$PY -m tv2.run $C --name e8g_fadd_lg --set "${S[@]}" "face=[$F, pe_core_l14, pe_core_g14]" >> $L 2>&1
echo "$(date '+%F %T') E2 probes done" >> $L

declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for T in g_peg g_pelg; do
  A="pe_core_g14"; [ $T = g_pelg ] && A="pe_core_l14, pe_core_g14"
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}" "face=[${FACE[$m]}, $A]" >> $L 2>&1; done
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}, $A]" >> $L 2>&1; done
done
for d in tailor_v7/runs/*_p2r1_*_g_peg tailor_v7/runs/*_p2r1_*_g_peg_full tailor_v7/runs/*_p2r1_*_g_pelg tailor_v7/runs/*_p2r1_*_g_pelg_full; do
  ln -sfn "$PWD/$d" tailor_v7/x8/runs/
done
echo "$(date '+%F %T') E2 members done" >> $L

lst() {  # suffix ("" or _full), then tags
  local s=$1; shift; local h="" m t
  for m in $M; do for t in "$@"; do h+="${m}_$t$s,"; done; done
  echo ${h%,}
}
for s in "" _full; do
  for f in "fam8_peg:e_s2 g_peg" "fam8_lg:g_pe g_peg" "fam12_peg:e_s2 g_pe g_peg" "fam8_pelg:e_s2 g_pelg"; do
    n=${f%%:*}; t=${f#*:}
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n$s --ng $(lst "$s" $t) --g $(lst "$s" $t) >> $L 2>&1
  done
done
echo "$(date '+%F %T') E2 DONE" >> $L
