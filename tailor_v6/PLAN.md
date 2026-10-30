# tailor_v6 plan (started 2026-10-25)

USER 2026-10-25: "Do 1 & 3 then 4". Start point: p024 (`p024_fam6_d1_siglip_full_ageall`) = p023's models with the
age cue on every list (USER DECISION 2026-10-25: no score term may depend on the list language). CV 15.64, estimator
21.00 (p023 with the language switch: 20.38). Rules: `docs/compliance.md`, `docs/organiser_faq_2026-10.md`.
Runs: `TV_ROOT=tailor_v6`, logs `tailor_v6/runs/*.out`, one GPU worker.

## E1. Language-blind age cue (item 1): win back the Bangla cost of dropping the switch
The age cue helps English lists and hurts Bangla ones (B4). Instead of switching it off by language, make the cue
itself robust, the same for every pair. `e1_cues.py`: voice-age source (audeering 6 / 24 layer, ridge on our voice
embeddings, mean of the three), cap on the age gap, weight, voice-duration reliability, face-age agreement gate.
Free settings on CV only; one estimator call per variant. Rule (fixed before the run): replace p024's cue only if
the estimator improves by >= 0.35 and CV is not worse by more than 0.10. Already known (tailor_v5 B4b, p021):
voice-age disagreement gate no gain; ridge 20.97 vs 21.21 (within noise).

## E3. More VoxBlink2 (item 3)
Since snapshot s2 (p020-p024: 32,326 voice rows) the fetch added 9,901 non-South-Asian speakers in 35 languages
(18,840 clips; snapshot s3 = 51,186 voice / 51,460 face rows); the South Asian list is unchanged (6,190).
`sweeps/chain_e3.sh`: e_s2 (reproduces p024: proof that `sweeps/f_e.sh` is the recipe), e_s3 (same shares),
e_s3vb10 (voxblink2 group share 0.05 -> 0.1). A winner needs CV and estimator both better (estimator gap > 0.35).
The best cue from E1 is applied afterwards by `tv2.rescore` (no retrain).

## E4. What do the features know beyond gender and age? (item 4, paper)
On attribute-matched negatives (same gender, |age gap| <= 5 y) the system is near 31-33% EER; C1 showed the loss
cannot fix it. Step 1 (diagnostic): probe heads with one face encoder (or one voice encoder) swapped at a time, CV
EER on matched vs mismatched negatives -> which encoders carry identity information beyond the attributes.
Step 2 depends on step 1 (e.g. extract a face-shape or voice-quality representation if no encoder carries it).
