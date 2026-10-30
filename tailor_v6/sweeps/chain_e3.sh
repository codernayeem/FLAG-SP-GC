#!/usr/bin/env bash
# tailor_v6 item 3 (USER 2026-10-25 "Do 1 & 3 then 4"): retrain the p024 recipe on the grown VoxBlink2 (s3).
# e_s2 = the p024 recipe on p024's snapshot: must reproduce p024 (CV 15.64, EST 21.00) -> proves f_e.sh is the recipe.
# e_s3 = s3, the rows embedded by 2026-10-25 19:30 (51,166 voice / 51,444 face de-duplicated rows; s2 + 9,901 new non-South-Asian VoxBlink2 speakers, 35 languages).
# e_s3vb10 = s3 with the voxblink2 group share doubled (0.05 -> 0.1, from vox2dev; late 0.025 -> 0.05).
cd "$(dirname "$0")/../.."
L=tailor_v6/runs/chain_e3.out
# done 2026-10-25 (reproduced p024 exactly): bash tailor_v6/sweeps/f_e.sh e_s2 32326 32569 >> $L 2>&1
bash tailor_v6/sweeps/f_e.sh e_s3 51166 51444 >> $L 2>&1
bash tailor_v6/sweeps/f_e.sh e_s3vb10 51166 51444 tailor_v6/sweeps/vb10.txt >> $L 2>&1
echo CHAIN_E3 DONE >> $L
