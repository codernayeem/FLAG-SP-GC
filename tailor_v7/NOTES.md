# tailor_v7 notes

Plan: `PLAN.md`. EST = ground-truth estimator, not CodaBench. Base: p024 (CV 15.64, EST 21.00).

## E5. Pitch / vocal-tract cue (2026-10-26 00:40, `e5_pitch.py`, `analysis/e5_pitch_p024.md`): NEGATIVE
Praat on 29k clips (CV trial voices, 4 clips of 3,216 training ids, dev voices; no errors, 7 clips unvoiced).
Ridge face embeddings (clip_vitl14, farl_b16, arcface_r100, facenet) -> identity-mean voice value, training ids only:
train residual sd f0 3.4 semitones, vtl 0.61 cm. Held-out positives: f0 r 0.65 overall but only 0.25 within men and
0.18 within women; vtl r 0.58 overall, -0.02 / 0.06 within gender. So the face predicts pitch mostly through gender,
which the gender cue and the gender-direction removal already cover.
| variant (weight on CV) | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p024 | 15.64 | 21.00 | 19.44 | 17.92 | 23.22 | 23.43 |
| f0, w 0.02 | 15.68 | 21.42 | 19.25 | 18.63 | 23.83 | 23.98 |
| vtl, w 0.02 | 15.61 | 21.56 | 19.05 | 18.63 | 24.44 | 24.11 |
| f0 + vtl, w 0.02 each | 15.63 | 21.52 | 19.05 | 18.63 | 24.44 | 23.98 |
CV picks the smallest grid weight and stays flat; the estimator gets worse by 0.4-0.6, on Bangla and gender lists.
Rule (EST >= 0.35 better, CV not worse by > 0.10): nothing passes. No pitch cue. Unlike the age cue, there is no
external face-side model here, so the cue holds nothing the head has not already learned from the same training ids.

## E6. New encoders, step 1: face probes (2026-10-26 06:02, `sweeps/e6_probes.sh face`, `analysis/e6_matched.md`)
fgen3 extracted for every face source (00:24-05:47, 40 faces/s, no errors). Probe = tailor_v6 E4 recipe (p024 member
config, SigLIP, s2, holdout, seeds 0-2; EST = one head, not CodaBench). ref = facenet + arcface_r100 + clip_vitl14.
| probe | CV | EST | ng_en | ng_bn | g_en | g_bn | matched (emb) | mismatched (emb) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ref (tailor_v6 E4) | 15.94 | 21.50 | | | | | 27.96 | 15.12 |
| ref + FaRL (tailor_v6 E4) | 15.88 | 21.39 | | | | | 25.94 | 14.70 |
| PE-Core L alone | 17.41 | 23.68 | 21.63 | 19.91 | 26.07 | 27.11 | 29.80 | 16.68 |
| DFN5B H alone | 18.95 | 25.37 | 23.02 | 21.34 | 28.11 | 29.02 | 31.76 | 17.90 |
| MetaCLIP2 worldwide H alone | 18.07 | 23.41 | 21.03 | 20.06 | 24.64 | 27.93 | 30.06 | 17.30 |
| **ref + PE-Core L** | **15.62** | **21.18** | 19.25 | 19.49 | 22.00 | 23.98 | 26.31 | 14.62 |
| ref + DFN5B H | 15.64 | 21.40 | 19.64 | 20.06 | 21.38 | 24.52 | 27.02 | 14.81 |
| ref + MetaCLIP2 H | 15.67 | 21.26 | 19.05 | 19.35 | 22.40 | 24.25 | 26.74 | 14.82 |
Alone, PE-Core L is on par with CLIP ViT-L (17.35) and better than FaRL (18.18). Added to the ref set, all three pass
the probe rule (CV >= 0.2 better, EST not worse by > 0.35); PE-Core is best on CV, EST and matched negatives (-0.32 on both
CV and EST; FaRL tied on both). One head only, so the EST gain is still inside noise: the families decide. Step 2: families g_pe (+PE-Core in every member) and g_pemc
(+PE-Core + MetaCLIP2), `sweeps/f_g.sh`, `sweeps/chain_g.sh` (ReDimNet extraction paused at mavv1, resumes after).

## E6 step 2: face families (2026-10-26 08:04, `sweeps/chain_g.sh`, `runs/chain_g.out`): NEGATIVE
p024 recipe (s2, 4 members, SigLIP, age cue on every list); the new encoder is added to each member's own face set.
Reference e_s2 = p024 retrained exactly (holdout CV 15.64, full EST 21.00). CV = holdout family, EST = full family.
| family | CV (holdout) | EST (full) | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| e_s2 = p024 | 15.64 | 21.00 | 19.44 | 17.92 | 23.22 | 23.43 |
| g_pe (+PE-Core L) | 15.51 | 21.08 | 19.25 | 18.35 | 23.42 | 23.30 |
| g_pemc (+PE-Core L + MetaCLIP2) | 15.63 | 21.15 | 19.05 | 18.35 | 22.81 | 24.39 |
CORRECTION 2026-10-27: the member sentence written here before was wrong. Per member, holdout CV / full EST, p024 -> +PE:
fn_r100_clip 15.94 -> 15.62 / 21.52 -> 21.39; fn_r100_fc7_clip 16.18 -> 15.60 / 21.11 -> 21.58; mlp 16.99 -> 16.50 /
22.60 -> 22.54; fn_farl_cliph 16.81 -> 16.48 / 22.69 -> 22.11. Every member gains on CV (mean -0.43), EST mean -0.07; the
family gains only -0.13 because PE in every member makes the members more alike (less ensemble diversity).
Rule (CV and EST both better, EST gap > 0.35): neither passes.
p024 stays. The one-head probe gain (-0.32 / -0.32) did not survive the family: the four members already share most of
what PE-Core adds. Not tried (would be a selection on the estimator): PE only in the two members where it helps.
Next: ReDimNet extraction (vgen4, all voice sources, ~16 h), then the voice probes (`sweeps/e6_probes.sh voice`).

## E6 step 3: ReDimNet voice probes (2026-10-27 07:17, `sweeps/chain_g2.sh` resume, `runs/e6_probes.out`): NEGATIVE
vgen4 extracted for all 16 voice sources (WSL restart on 2026-10-26 stopped it in mavv1; resumed 2026-10-27 00:34,
done 07:13; row counts equal wespeaker_r293 everywhere except one voxblink2 file also missing for vb2_samr100ft).
| probe | CV | EST (one head) | ng_en | ng_bn | g_en | g_bn | matched (emb) | mismatched (emb) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ref (tailor_v6 E4) | 15.94 | 21.50 | | | | | 27.96 | 15.12 |
| ReDimNet M alone | 18.94 | 24.15 | 22.42 | 21.76 | 27.09 | 25.34 | 30.43 | 19.29 |
| ref + ReDimNet M | 16.02 | 21.40 | 19.05 | 19.77 | 23.22 | 23.57 | 27.25 | 14.89 |
Probe rule (CV >= 0.2 better, EST not worse by > 0.35): fails on CV (+0.08). Its voice-voice EER on FLAG train is the
best we have (3.00), but the ref voice set already holds two VoxBlink2-trained encoders; the cross-modal head gains
nothing. No ReDimNet family. E6 closed: no new encoder beats p024.

## E6 step 2b: 8-member mix, p024 members + g_pe members (2026-10-27, CPU only, `x8/` symlinked runs): TIE, best so far
One pre-chosen candidate (no subset search): equal mean of the 4 p024 members and their 4 +PE-Core twins, same tracks.
| family | CV (holdout) | EST (full) | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p024 (e_s2) | 15.64 | 21.00 | 19.44 | 17.92 | 23.22 | 23.43 |
| fam8_mix | 15.44 | 20.80 | 19.44 | 17.92 | 22.81 | 23.02 |
Both better by 0.20, but the family rule needs an EST gap > 0.35: not a pass; within noise (CV ~0.3). Only the gender
cells move. Candidate for the user's decision (CodaBench selection among own systems is allowed), not adopted.
CodaBench (user, 2026-10-27): p025 = 16.95 (13.69, 13.37, 18.94, 21.80) vs p024 17.25: -0.30, NEW BEST. Lesson: mixing
members with and without a new encoder keeps ensemble diversity; the all-members family (g_pe) loses it.

## E7: full study of ReDimNet v1, then ReDimNet2 (USER 2026-10-27; plan written before any result)
Current references: p024 (CodaBench 17.25; CV 15.64 / EST 21.00) and p025 = fam8_mix (CV 15.44 / EST 20.80, frozen,
upload candidate). One-head probe ref: 15.94 / 21.50. E6 tested only one use (redimnet_m added, one head): CV +0.08.
Stage 1 (`sweeps/e7_stage1.sh`, existing redimnet_m features, head training only, ~2 h GPU):
- a) swap probes: redimnet_m replaces each of the 5 voice encoders (5 one-head runs). Probe rule as before.
- b) family g_rd: redimnet_m added to every p024 member (like g_pe), whatever the probes say (E6 showed probe and family
  can disagree). Family rule vs p024: CV and EST both better, EST gap > 0.35.
- c) mixes: fam8_rd_mix (p024 + g_rd), fam12_pe_rd_mix (p024 + g_pe + g_rd); compared to p025 (both better, EST > 0.35
  to replace it). Only these two, fixed in advance.
Stage 2 (extraction, about a day of GPU, after stage 1): other v1 checkpoints that differ in training data / stage,
one new pass for both: b6-vox2-ft_lm (largest, VoxCeleb2 only) and M-vb2-ptn (VoxBlink2 only, before fine-tuning);
then the stage-1 tests that stage 1 shows to be useful (add / best swap / family / mix).
Stage 3: ReDimNet2 B6 lm vb2+vox2_v0 (PalabraAI/redimnet2, MIT, Interspeech 2026; Vox1-H 0.67 vs 1.28 for v1 M), same tests.

### E7 stage 1 result (2026-10-27 22:32, log `runs/e7_stage1.out`, `analysis/e7_swap_matched.md`)
| run | CV | EST (not CodaBench) | rule |
|---|---:|---:|---|
| probe ref (one head) | 15.94 | 21.50 | |
| swap out wespeaker_r293 | 16.16 | 21.15 | fail (CV worse) |
| swap out ecapa_sb | 15.92 | 21.40 | fail |
| swap out wespeaker_r34 | 15.74 | 21.34 | pass, at the border (CV -0.20) |
| swap out aud24_l12 | 15.43 | 22.41 | fail (EST +0.91; CV -0.51) |
| swap out vb2_samr100ft | 16.09 | 21.52 | fail |
| p024 (fam6 e_s2) | 15.64 | 21.00 | |
| fam6_g_rd (+redimnet_m in every member) | 15.35 | 20.79 | tie (EST gap 0.21 < 0.35) |
| p025 (fam8_mix e_s2 + g_pe) | 15.44 | 20.80 | |
| fam8_rd_mix (e_s2 + g_rd) | 15.49 | 20.82 | fail vs p025 |
| fam12_pe_rd_mix (e_s2 + g_pe + g_rd) | 15.51 | 20.75 | fail vs p025 |
- Members with redimnet_m are not better one by one (CV 16.02/16.27/16.91/16.82 vs 15.94/16.18/16.99/16.81); the family
  gain (-0.29 CV) is within member noise. Unlike PE-Core, mixing g_rd with p024 adds nothing (the voice side already has
  5 encoders; a 6th is redundant).
- ReDimNet v1 M (vb2+vox2+cnc ft_mix) gives no rule-passing gain in any use. p025 stays.
- Swapping out aud24_l12 helps CV a lot but hurts the estimator (English cells): aud24 carries something dev-relevant
  that our CV does not reward. Keep it.

### E7 stage 2 skipped, stage 3 started (2026-10-27 22:55, USER: "Go ReDimNet2")
- Stage 2 (other v1 checkpoints) skipped: v1 M gave nothing in stage 1.
- Stage 3: `tailor_v0/tailor/voice_redim2.py` (pass vgen5, `redimnet2_b6`: B6 lm vb2+vox2_v0, sha256 = GitHub's asset
  digest). Test batch: fp16 vs fp32 min cosine 0.999997; 7.8 ms per 3 s segment at batch 16 (2 GB); batch 64+ spills
  past the 12 GB card (37-48 ms). Script `sweeps/e7_stage3.sh`: extraction (~10 h), then the stage-1 tests plus the
  alone / add probes; same rules (probe vs 15.94 / 21.50, family vs p024, mixes vs p025). Log `runs/e7_stage3.out`.
- If a winner uses redimnet2_b6, `tv2/evallists.py` needs vgen5 + finalize_vgen5 in PASSES / FINALIZE before freezing.
- 23:00 first pilot ran at 1 item/s: cuDNN plans every new input shape on the host (~4-5 s for B6) and whole clips
  (<= 6 s) almost all have their own length. Fix: only 3 s windows use cuDNN + fp16; other lengths run fp32 without
  cuDNN (47 ms, cosine 1.000000). Pilot part deleted, restarted 23:02: 18.8 items/s on lists_devdry (v1 M 10.6).
- 2026-10-28 04:31 the machine went down during vox2dev_4 (12 sources + vox2dev_3 finished; vox2dev_4 34,278 of 94,292).
  Two parts had DONE written but truncated arrays (no fsync before DONE); moved to `runs/bad_parts_vox2dev_4/`.
  Left to do: rest of vox2dev_4, vox2dev_5, vox2dev_6 (~2 h), then the tests (~1.5 h). Resume = rerun `sweeps/e7_stage3.sh`.

### E7 stage 3 result (2026-10-28 19:44, log `runs/e7_stage3.out`, `analysis/e7_r2_matched.md`)
| run | CV | EST (not CodaBench) | matched-neg EER (emb) | rule |
|---|---:|---:|---:|---|
| probe ref (5 voices) | 15.94 | 21.50 | 27.96 | |
| redimnet2_b6 alone | 16.55 | 23.35 | 26.90 | (v1 M alone 18.94 / 30.43) |
| ref + redimnet2_b6 | 15.81 | 21.05 | 26.61 | fail (CV -0.13) |
| swap out r293 | 15.83 | 21.27 | 27.16 | fail |
| swap out ecapa_sb | 15.63 | 21.35 | 26.99 | pass |
| swap out r34 | 15.46 | 21.28 | 26.14 | pass (best) |
| swap out aud24_l12 | 15.10 | 21.87 | 26.54 | fail (EST +0.37) |
| swap out vb2_samr100ft | 15.81 | 21.31 | 27.19 | fail |
| fam6_g_r2 (B6 added to every member) | 15.32 | 20.88 | | tie vs p024 (EST gap 0.12) |
| fam8_r2_mix (e_s2 + g_r2) | 15.48 | 20.94 | | fail vs p025 |
| fam12_pe_r2_mix (e_s2 + g_pe + g_r2) | 15.38 | 20.92 | | fail vs p025 |
- B6 alone is the best single voice encoder we have, and alone it carries more voice information beyond gender and age
  than the five-encoder set (matched EER 26.90 vs 27.96). Speaker-ID strength does transfer, unlike v1 M.
- Added as a sixth encoder it is mostly redundant; replacing r34 (or ecapa_sb) with it is better than adding it.
- aud24_l12: removing it improves CV a lot and hurts the estimator, now for v1 and v2 alike. Keep it.
- No family or mix beats p025. All E6/E7 families sit at CV 15.3-15.5 / EST 20.8-21.0: the voice side is saturated
  for this head recipe.
- Not run (not in the pre-registered set): a family with r34 -> B6 in every member, and its mix with g_pe.

### E7 stage 3b (2026-10-28, USER: "DO 1"; plan written before any result)
`sweeps/e7_stage3b.sh`: wespeaker_r34 -> redimnet2_b6 (the best passing swap) in every p024 member.
- families g_r2s (own faces) and g_pe_r2s (+ pe_core_l14); rule vs p024 (15.64 / 21.00): both better, EST gap > 0.35.
- mixes, only these two: fam8_r2s_pe_mix = g_r2s + g_pe_r2s (p025 with r34 -> B6), fam8_r2s_gpe_mix = g_r2s + g_pe.
  Rule vs p025 (15.44 / 20.80): both better, EST gap > 0.35 to replace it; both better by less = an upload candidate
  for the user to decide (p025 itself was -0.20 / -0.20 and gained 0.30 on CodaBench).

### E7 stage 3b result (2026-10-28 20:51, log `runs/e7_stage3b.out`)
| system | CV | EST (not CodaBench) | rule |
|---|---:|---:|---|
| p024 (e_s2) | 15.64 | 21.00 | |
| fam6_g_r2s | 15.18 | 21.14 | fail (EST worse) |
| fam6_g_pe_r2s | 15.03 | 20.98 | tie (EST gap 0.02) |
| p025 (fam8_mix) | 15.44 | 20.80 | |
| fam8_r2s_pe_mix | 15.04 | 20.96 | fail (EST +0.16) |
| fam8_r2s_gpe_mix | 15.24 | 20.84 | fail (EST +0.04) |
- B6 in place of r34 gives the best CV of any system (15.03-15.04), but the estimator does not move.
- Per CV cell (fam8_r2s_pe_mix vs p025): MAV cells -0.50 to -0.95, VoxCeleb -0.20 / -0.45, FLAG cells only -0.12 / -0.24.
  The gain is on the external-domain CV (MAV-Celeb, VoxCeleb), little on the FLAG-domain cells, matching the flat
  estimator. B6 does not help the challenge data.
- E7 closed: neither ReDimNet v1 nor v2 beats p025. p025 stays.
- Lesson for the paper: a much better speaker-ID encoder (Vox1-H 0.67 vs ~1.3) improves cross-modal matching on
  external data but not on the FLAG dev lists; the voice side is not the bottleneck there.

## E8: attribute-matched negatives on the new features (USER 2026-10-28 "Do 3"; plan written before any result)
The proposal "train on same-gender, same-age hard pairs" repeats tailor_v5 C1 (NEGATIVE: matched-negative EER stayed
32.7-33.3 under every loss option; conclusion: limited by the features). Since then B6 and PE-Core added features with
more information beyond gender and age (B6 alone: emb matched 26.90 vs 27.96 for the five voices). E8 reruns the C1
options on the current best one-head config (p2r1_fn_r100_clip_l12 + pe_core_l14, r34 -> redimnet2_b6; ref run
`p2r1_fn_r100_clip_l12_g_pe_r2s`, CV 15.13 / EST 20.86): w_wg 0.3, attr_neg 0.3 and 1.0 (band 5), attr_batches 0.25,
attr_batches 0.25 + attr_neg 0.3. Script `sweeps/e8_attr.sh`, ~12 min. Rule: probe rule vs that ref. A pass goes on
to a family; otherwise C1's conclusion holds on the new features too.

### E8 result (2026-10-28 21:16, log `runs/e8_attr.out`, `analysis/e8_matched.md`): NEGATIVE
| run | CV | EST (not CodaBench) | sys matched | sys mismatched | emb matched |
|---|---:|---:|---:|---:|---:|
| ref g_pe_r2s (one head) | 15.13 | 20.86 | 31.48 | 12.33 | 25.75 |
| w_wg 0.3 | 15.30 | 20.93 | 31.36 | 12.58 | 25.75 |
| attr_neg 0.3 | 15.30 | 20.88 | 31.36 | 12.49 | 25.79 |
| attr_neg 1.0 | 15.53 | 21.23 | 31.04 | 12.65 | 25.68 |
| attr_batches 0.25 | 15.57 | 21.72 | 30.72 | 13.13 | 26.76 |
| attr_batches 0.25 + attr_neg 0.3 | 15.46 | 21.24 | 30.72 | 12.90 | 26.20 |
- Every variant is worse overall (CV +0.17 to +0.44, EST tie or worse). The hard-pair pressure buys at most 0.8 on
  matched negatives and pays more on the easy (mismatched) ones; the embedding's own matched EER does not move.
- C1's conclusion holds on the new features. Across E4-E8 the matched-negative EER of the embedding moved only with the
  FEATURES (27.96 five voices + 3 faces -> 25.75 with PE-Core + B6), never with the loss. For the paper.

## E9: the real training mix (2026-10-29, USER: "Go")
Finding (CPU count, p025 member config, rows_snapshot s2): batches draw 512 DISTINCT identities (train.replace false),
so FLAG (70 ids) fills at most 13.7% of a batch. Configured vs real share per batch (simulated torch.multinomial):
main phase flag 21.1 -> 11.4%, vox2dev 42.1 -> 48.2, sa 10.5 -> 11.5, savb 10.5 -> 12.4, voxblink2 5.3 -> 6.1,
vox2test 5.3 -> 5.5, mavv1 5.3 -> 4.9; late phase (last 15%) flag 31.6 -> 13.1, savb 26.3 -> 36.4, sa 26.3 -> 30.3,
vox2dev 5.3 -> 7.5. Each FLAG voice clip is seen ~59 times per seed, a vox2dev clip ~2, a savb clip ~15.
Unused: mavv2 (84 ids; hurt on 2026-10-07, old recipe), mavv3 (share 0), vox1test (40 ids), VoxBlink2 beyond s2.
Plan: `sweeps/e9_mix.sh`, one head, probe rule vs ref (logged 15.94 / 21.50, rerun as e9_ref): replacement sampling
with the real-mix shares (control), the configured shares, FLAG 30/45 and late 50; no replacement FLAG 10 and 5.

### E9 result (2026-10-29 00:54; one head p2r1_fn_r100_clip_l12, CV / estimator, not CodaBench)
| run | FLAG real share main/late | CV | CV FLAG ng / g | CV MAV-H / MAV-U / Vox-U | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e9_ref (= logged ref, deterministic) | 11.3 / 13.1 | 15.94 | 11.26 / 17.89 | 15.07 / 17.30 / 10.90 | 21.50 | 19.44 | 19.77 | 22.81 | 23.98 |
| e9_rep_ctrl (replacement, real mix) | 11.4 / 13.1 | 16.16 | 11.37 / 17.42 | 15.45 / 17.92 / 11.15 | 21.64 | 19.84 | 20.48 | 22.20 | 24.05 |
| e9_rep | 20.9 / 31.2 | 16.45 | 11.61 / 17.65 | 16.93 / 18.27 / 12.05 | 21.50 | 20.04 | 20.20 | 21.79 | 23.98 |
| e9_rep30 | 28.4 / 40.9 | 16.72 | 11.85 / 17.54 | 17.93 / 18.75 / 12.33 | 21.32 | 20.83 | 19.63 | 21.79 | 23.02 |
| e9_rep_l50 | 21.1 / 43.6 | 16.65 | 11.73 / 17.77 | 17.33 / 18.55 / 12.05 | 21.55 | 20.44 | 19.91 | 22.00 | 23.84 |
| e9_lo10 | 8.3 / 9.3 | 15.97 | 11.26 / 18.01 | 14.83 / 17.30 / 10.78 | 21.65 | 19.44 | 19.77 | 23.01 | 24.39 |
| e9_lo05 | 5.4 / 6.1 | 16.20 | 11.61 / 18.13 | 14.27 / 17.53 / 10.55 | 21.84 | 19.05 | 19.91 | 24.03 | 24.39 |
- No variant passes the probe rule (overall CV is worse for every one); the current mix is a local optimum overall.
- But the FLAG share trades the TRACKS, on CV FLAG cells and the estimator alike, and monotonically: more FLAG helps
  the gender (same-gender negatives) lists (CV FLAG g 18.13 -> 17.89 -> 17.54; EST g_en 24.03 -> 22.81 -> 21.79,
  g_bn 24.39 -> 23.98 -> 23.02 from 5% to 11% to 28%) and hurts no_gender (CV FLAG ng 11.26 -> 11.85, EST ng_en
  19.44 -> 20.83). More FLAG costs the MAV/Vox CV cells (less external data per batch), which dominate overall CV.
- Follow-up candidate (needs the user's go): per-track system, no_gender members = p025, gender members retrained with
  the e9_rep30 sampling (the track may switch a term/model: compliant). Rule vs p025 on the estimator and CV FLAG cells.

### E9b result (2026-10-29 01:47; `sweeps/e9b_track.sh`, CV / estimator, not CodaBench) -> NEGATIVE
- Probes (one head): FLAG 45/60 % EST 21.90 (g_en 23.01, g_bn 22.75), FLAG 60/80 % 21.72 (22.20, 22.75): the gender
  gain stops at ~28 %; no_gender keeps getting worse (ng_en 21.63, 22.02).
- The gain does not carry to the other members: with FLAG 28 % the mlp and farl/cliph members get g_en 25.5-27.1
  (p025 twins ~23-24); only fn_r100_clip(_pe) and fc7 keep g_en ~21.4-22.4.
- Families (ng = p025 members, unchanged; g = FLAG-28 % members):
  | family | holdout CV | CV FLAG g | full EST | g_en | g_bn |
  |---|---:|---:|---:|---:|---:|
  | p025 fam8_mix | 15.44 | 17.77 | 20.80 | 22.81 | 23.02 |
  | fam8_trk28 (g = 8 new) | 16.17 | 18.84 | 20.73 | 22.81 | 22.75 |
  | fam16_trk28b (g = p025 + 8 new) | 15.73 | 18.13 | 20.90 | 23.63 | 22.62 |
- Estimator tie (-0.07), CV FLAG gender cell WORSE (18.84 vs 17.77): fails the rule. The one-head gender gain was
  member-specific and averages out in the 8-member ensemble. p025 stays. FLAG share closed.

### E10 result (2026-10-29; `sweeps/e10_unused.sh`, one head vs e9_ref 15.94 / 21.50; estimator, not CodaBench) -> NEGATIVE
| run | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| e10_mav2_03 (+MAV-Celeb v2 3 %) | 16.10 | 21.47 | 19.25 | 19.63 | 22.61 | 24.39 |
| e10_mav2_06 | 16.20 | 21.47 | 19.44 | 19.77 | 21.59 | 25.07 |
| e10_vox1t_03 (+VoxCeleb1 test 3 %) | 16.03 | 21.57 | 19.25 | 19.63 | 23.42 | 23.98 |
| e10_both_03 | 16.19 | 21.23 | 19.05 | 19.63 | 22.00 | 24.25 |
CV worse in all (no probe pass); estimator ties. The unused sources stay out.

### E11 result (2026-10-29; `sweeps/e11_video_ema.sh`, `e11_subsets.py`; estimator, not CodaBench) -> NEGATIVE
New option `train.same_video` (tv2.train.VideoPairs; test in tests/test_heads.py): for a fraction p of batch identities
the voice row comes from the same video as the face row (external sources; FLAG has no video ids).
| run (one head, ref e9_ref 15.94 / 21.50) | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| e11_sv25 | 16.16 | 21.44 | 19.25 | 19.91 | 22.61 | 23.98 |
| e11_sv50 | 16.13 | 21.45 | 19.25 | 19.77 | 22.81 | 23.98 |
| e11_sv100 | 16.22 | 21.27 | 19.05 | 19.77 | 22.40 | 23.84 |
| e11_ema999 = e11_ema9995 | 16.07 | 21.57 | 19.44 | 19.77 | 23.22 | 23.84 |
- Same-video pairing: CV worse (+0.2-0.3), estimator -0.05 to -0.23 (tie). No probe pass.
- EMA: both decays give identical results because the trainer's ramp min(d, (1+t)/(10+t)) is still 0.9978 at step
  4000, so d never applies (effective window ~450 steps; tailor_v5 d_ema had the same limit). Tie/worse.
- E11c per-track member subsets of p025 (all 255 subsets per track, chosen on the track half of cv_overall; a first
  pass used all 4 cells per track by mistake, e11c_cvsub, and e11c_nofarl = drop the farl pair):
  | family | holdout CV | holdout EST | full EST |
  |---|---:|---:|---:|
  | p025 fam8_mix | 15.44 | 21.09 | 20.80 |
  | e11c_cvsub2 (ng: fn_r100_clip x2 + fc7_pe; g: 5 members) | 15.15 | 21.31 | 20.86 |
  | e11c_cvsub (wrong criterion) | 15.43 | 21.00 | 20.64 |
  | e11c_nofarl (6 members) | 15.51 | 20.83 | 20.83 |
  CV gain of the CV-chosen subset does not carry to the estimator (selection noise over 255 subsets). Equal 8-member
  mean stays.
