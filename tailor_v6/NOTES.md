# tailor_v6 notes

Plan: `PLAN.md`. EST = ground-truth estimator, not CodaBench. Every number below is on the p024 recipe unless stated.

## p024 (2026-10-25): the compliant p023
USER DECISION 2026-10-25: no score term may depend on the list language. p024 = p023's models rescored with the age
cue on every list (`tailor_v2/SYSTEMS.md`). CV 15.64, EST 21.00 (19.44 / 17.92 / 23.22 / 23.43); no age cue at all:
CV 16.39, EST 21.13. Frozen + verified; zip `subs/tailor_v5_fam6_d1_siglip_full_ageall.zip`, awaiting upload.

## E1. Language-blind age cues (2026-10-25 19:07, `e1_cues.py`, `analysis/e1_cues_p024.md`): NEGATIVE
Every variant is the same for every pair of every list; free settings chosen on CV, one estimator call each.
| variant | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p024 (audeering 6-layer voice age, w 0.06) | 15.64 | 21.00 | 19.44 | 17.92 | 23.22 | 23.43 |
| no age cue | 16.39 | 21.13 | 20.24 | 16.50 | 25.46 | 22.34 |
| audeering 24-layer voice age | 15.44 | 21.27 | 19.25 | 18.07 | 24.03 | 23.71 |
| ridge voice age (our voice embeddings -> face age) | 15.52 | 20.88 | 19.25 | 16.93 | 24.85 | 22.48 |
| ridge, gap capped at 16 y (CV) | 15.41 | 20.84 | 19.44 | 16.79 | 24.64 | 22.48 |
| mean of the three voice ages | **15.30** | 20.96 | 19.64 | 17.64 | 23.83 | 22.75 |
| audeering 6, voice-duration reliability (d0 1 s, CV) | 15.57 | 20.90 | 19.44 | 17.64 | 23.22 | 23.30 |
| audeering 6, face-age agreement gate (t 40, CV) | 15.62 | 21.00 | 19.64 | 17.78 | 23.83 | 22.75 |
The weight grid (0.03-0.12) chose 0.06 for every source; caps chose "none" except ridge.
Rule (fixed before the run): EST at least 0.35 better and CV not worse by > 0.10. Nothing passes; keep p024's cue.
Reading: no reliability signal we can compute per pair (voice duration, face-age disagreement, two voice-age models)
finds the pairs where the age cue hurts on Bangla. The ridge voice age (computed from speaker embeddings) behaves like
"no age cue" on the Bangla lists (16.93 / 22.48) and costs on gender/English (24.85), i.e. it trades cells instead
of fixing the shift. Local CV cannot see the effect at all (its unheard-language cells, Urdu MAV-Celeb and
non-English VoxCeleb2, all gain from the age cue), so any further tuning would be tuning on the 30 dev identities.
Stop here; the averaged voice age (best CV, EST tie) is noted as an option, not adopted.

## E3. More VoxBlink2 (item 3), started 2026-10-25 19:10 (`sweeps/chain_e3.sh`, `sweeps/f_e.sh`)
- e_s2 = the p024 recipe retrained from scratch with `f_e.sh` on p024's snapshot: family CV 15.64, full family EST
  21.00 (19.44 / 17.92 / 23.22 / 23.43), every member CV identical to p024's. p024 is reproducible by retraining.
- Two bookkeeping bugs found and fixed on the way (both only matter while the VoxBlink2 fetch appends rows):
  1. `tailor_v4/snapshot.py` printed item counts, but `rows_snapshot` cuts the de-duplicated `rows_table` (one row per
     sha1). The item count is a little larger (s3: 51,186 items = 51,166 rows), so the limit reached 20 rows of the
     next fetch round once it was embedded (19:38). It now prints row counts; `tv2.system.snapshot` refuses a limit
     above the rows present. s2 (32,326) is safe: those rows existed when p021-p024 were trained, and e_s2 reproduced
     p024. p020 (trained 2026-10-10 right at s2) may have seen 16 rows fewer; its frozen models are unaffected.
  2. `tv2.family` built its CV trials on the current rows instead of the members' snapshot. Only the VoxCeleb2/
     VoxBlink2 cells can shift (their 150 VoxBlink2 holdout ids are drawn from the snapshot); CV overall (FLAG + MAV
     cells) cannot. It now applies the members' common `rows_snapshot`.
- The first e_s3 run straddled the 19:38 fetch round (2 members on 51,166 rows, 6 on 51,186): void, moved to
  `runs/_void`, results rows renamed `void_*`. Rerun with s3 = {voice: 51166, face: 51444}.
- Note: CV across snapshots compares only on CV overall (FLAG + MAV cells): the VoxBlink2 holdout ids differ by snapshot.
- Result (2026-10-25 21:45), exact snapshots:
| family | VoxBlink2 rows (voice) | CV (holdout) | EST (all ids) | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| e_s2 = p024 | 32,326 | 15.64 | 21.00 | 19.44 | 17.92 | 23.22 | 23.43 |
| e_s3 (same shares) | 51,166 | **15.30** | 21.12 | 18.65 | 18.78 | 23.63 | 23.43 |
| e_s3vb10 (voxblink2 share 0.05 -> 0.1) | 51,166 | 15.39 | 21.16 | 18.65 | 18.21 | 24.64 | 23.16 |
  Members (holdout CV) s2 -> s3: 15.94 -> 16.04, 16.18 -> 16.42, 16.99 -> 16.58, 16.81 -> 16.82.
  Verdict (rule: CV and EST both better, EST gap > 0.35): NO WINNER. 9,901 extra non-South-Asian VoxBlink2 speakers
  give a small CV gain (-0.25 to -0.34, from the MAV cells) and an estimator tie (+0.12 / +0.16); doubling their share
  does not help. Consistent with tailor_v5 A (identities from the target region help, others do not): more speakers
  in other languages are not the lever. p024 stays. If the fetch reaches new South Asian speakers, that is the retrain
  trigger (`tailor_v4/snapshot.py`; the South Asian list is still 6,190).

## E4. What do the features know beyond gender and age? (item 4)
### Step 1 (2026-10-25 22:50, `sweeps/e4_probe.sh`, `e4_matched.py`, `analysis/e4_matched.md`)
Probe head = p024 member recipe (p2r1_fn_r100_clip_l12, SigLIP, s2, holdout, seeds 0-2). One face encoder (voices =
the p024 five) or one voice encoder (faces = facenet + arcface_r100 + clip_vitl14). Local CV (FLAG + MAV cells).
matched = negatives with the same predicted gender and |age gap| <= 5 y (17.4% of negatives), positives kept.
"emb" = embedding cosine alone (gender and age cues removed): what the features carry beyond the two attributes.
| probe | all (system) | matched (emb) | mismatched (emb) |
|---|---:|---:|---:|
| ref (3 faces, 5 voices) | 15.94 | 27.96 | 15.12 |
| face FaRL B/16 | 18.18 | **28.23** | 17.52 |
| face CLIP ViT-L/14 | 17.35 | 29.10 | 16.83 |
| face SENet50 VGGFace2 | 18.38 | 29.48 | 18.03 |
| face CLIP ViT-H/14 | 17.98 | 30.16 | 16.62 |
| face SigLIP2 So400m | 18.59 | 30.72 | 17.85 |
| face ArcFace r100 | 21.33 | 30.97 | 22.45 |
| face FaceNet | 19.37 | 32.46 | 19.90 |
| face AdaFace IR101 | 23.23 | 32.61 | 25.38 |
| face VGG-Face fc7 | 20.92 | 33.24 | 20.80 |
| face DINOv2 ViT-L/14 | 21.76 | 33.55 | 21.89 |
| face ArcFace r50 | 23.75 | 33.71 | 25.18 |
| voice SimAM-ResNet100 VoxBlink2 | 17.15 | **28.08** | 16.59 |
| voice WeSpeaker r293 | 17.38 | 29.14 | 16.74 |
| voice SimAM-ResNet100 VoxBlink2 + VoxCeleb2 ft | 17.08 | 29.26 | 17.36 |
| voice WeSpeaker r34 | 18.18 | 30.08 | 17.72 |
| voice ECAPA (organiser) | 19.84 | 30.82 | 20.77 |
| voice ECAPA SpeechBrain | 19.85 | 30.96 | 19.50 |
| voice audeering w2v2-24 layer 12 | 22.34 | 34.86 | 22.09 |
| voice WavLM Base+ SV | 22.43 | 36.98 | 23.11 |
| voice CommonLanguage LID | 28.16 | 38.76 | 33.34 |
| voice audeering w2v2-24 last layer | 23.69 | 39.32 | 22.31 |
Findings (paper material):
1. Beyond gender and age every encoder is weak: the best single encoders reach 28% EER on matched negatives, the
   full p024 member 28.0%. The explicit attribute cues make matched negatives worse (system 32.5%), as designed.
2. Face side: image-text models (FaRL, CLIP-L) and SENet50-VGGFace2 carry the most voice-relevant information beyond
   the attributes; margin-loss face-recognition models (ArcFace, AdaFace) and DINOv2 the least. What predicts a voice
   in a face is not identity-discriminative geometry. (tailor_v1 saw the same for overall EER; it holds after
   controlling for gender and age.)
3. Voice side: speaker-ID models trained on many speakers win (VoxBlink2 SimAM-ResNet100, 100k+ speakers, best;
   the VoxCeleb2 fine-tune does not add here); paralinguistic (audeering), self-supervised (WavLM) and language-ID
   embeddings are far behind, so the matched-negative signal is speaker identity, not age/emotion/language style.
4. Adding the VoxBlink2 voice encoders was already tested (tailor_v5 B5: CV gain, estimator tie). Step 2 tests face
   sets built from the semantic encoders.

### Step 2 (2026-10-25 23:20, `sweeps/e4b_faces.sh`): face sets from the semantic encoders, probe level
| face set (voices = p024 five) | CV | EST (one head) | matched (emb) | mismatched (emb) |
|---|---:|---:|---:|---:|
| ref: facenet + arcface_r100 + clip_vitl14 | 15.94 | 21.50 | 27.96 | 15.12 |
| farl_b16 + clip_vitl14 | 16.93 | 22.12 | 27.17 | 15.92 |
| clip_vitl14 + farl_b16 + senet50 | 16.68 | 22.92 | 27.13 | 15.84 |
| ref + farl_b16 | 15.88 | 21.39 | **25.94** | **14.70** |
| facenet + clip_vitl14 + farl_b16 + senet50 | 16.46 | 22.98 | 26.81 | 15.73 |
Rule (CV >= 0.2 better, EST not worse by > 0.35): nothing goes to a family. Dropping the face-ID encoders costs
overall CV (+0.5 to +1.0) and the estimator (+0.6 to +1.5) although matched negatives improve a little: the ID
encoders carry the gender/age part (mismatched negatives), the semantic ones the rest. Adding FaRL to the ref set
lowers the matched-negative EER by 2.0 points (27.96 -> 25.94) and mismatched by 0.4, but overall CV and the
estimator only tie (-0.06 / -0.11): matched negatives are 17% of negatives, and an EER is set where the two score
distributions cross, which is dominated by the easier mismatched negatives. p024 already has a FaRL member.

## tailor_v6 summary so far (2026-10-25)
- E1 language-blind age cue: negative (no reliability signal finds the Bangla failure; CV cannot see it).
- E3 more VoxBlink2 (9,901 non-South-Asian speakers): CV -0.3, estimator tie: no winner. p024 stays.
- E4 paper analysis: beyond gender and age every encoder sits near 26-28% EER on matched negatives; image-text face
  models and many-speaker speaker-ID models carry most of it; face-ID, paralinguistic, SSL and LID models least.
- Fixed: snapshot row counts, family CV snapshot, frozen scorer config (p024 bug), guards for forbidden scoring.
- p024 reproduced from scratch by `sweeps/f_e.sh e_s2 32326 32569` (exact).
