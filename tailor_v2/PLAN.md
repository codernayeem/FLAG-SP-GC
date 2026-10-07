# tailor_v2 plan (DRAFT 2026-10-07, for user review; nothing started)

Start point: tailor_v1 p013 = **23.16 on CodaBench dev** (ng_en 20.04, ng_bn 17.92, g_en 26.07, g_bn 28.61);
estimator 25.75, local CV 20.34. Weakest cells: gender/Bangla 28.6 and gender/English 26.1.

Principle: fine-tuning costs hours per encoder (the CLIP ViT-L run took 93 min and made the estimator worse), so first
measure, with cheap frozen-embedding runs (about 1 min each), where the score comes from and where the headroom is. Then
fine-tune only the one or two encoders the measurements point to, with a stop rule.

Rules unchanged (CLAUDE.md): no Tier A, no Bengali speech in audio-side training, external data declared, estimator by
score only. `nayeem_sub20_transfer_2026-10-08.zip` stays closed until the user says otherwise (it may reorder stage D).

## Stage A: measurement we can trust (half a day)
- A1 Noise: every comparison = mean of 3 seeds (seed spread on the estimator is about 1 point); report CV, estimator
  and per-cell numbers. Reference systems: `final_single` and the p013 ensemble, 3 seeds each.
- A2 Calibration: one CodaBench point says the estimator is 2.6 pessimistic (English lists 3.5 to 4.8, gender/Bangla 0.3).
  Use estimator and CV for ranking only; spend CodaBench uploads on large steps (>= 1 point on both).
- A3 Significance: the estimator only prints totals, so its uncertainty comes from the per-cell spread over seeds; local
  CV gets identity-bootstrap 95% intervals. A change counts only if it beats the seed spread on both.

## Stage B: dataset effects (frozen embeddings, about 40 short runs)
- B1 Leave-one-source-out and source-only: FLAG, MAV v1, v2, v3, VoxCeleb1 test, VoxCeleb2 test, VoxCeleb2 dev, VoxBlink2.
- B2 Scaling curves: identities (500, 1k, 2k, 4k, all 7.2k) and samples per identity (1, 5, 20, all).
- B3 Mix: domain weights (FLAG and MAV up-weighted), English-only vs all non-Bengali voices, augmented copies on/off.
- Output: which data move which cell, and whether more identities would still help (decides any new data fetch).

## Stage C: embedding effects (frozen, about 40 short runs + probes)
- C1 Single-encoder and leave-one-out tables per cell, face side (12 encoders) and voice side (6), on a fixed partner.
- C2 Linear probes per embedding: gender, age, identity (face-face / voice-voice EER), language; relate each probe to
  the cross-modal per-cell EER. Tells which attributes carry the match, especially within gender.
- C3 Headroom: replace single samples by per-identity mean embeddings in CV (cleaner inputs) for face, voice, both.
  Shows whether the face side or the voice side limits the score, which decides what to fine-tune.
- C4 Error analysis on CV gender cells: failing trials by age gap, language, source.

## Stage D: targeted light fine-tuning (only after B and C)
- Candidates in expected cost order, final choice from C: FaceNet (23M params, full fine-tune about 15-20 min), CLIP
  ViT-L or FaRL (last 1-2 blocks or LoRA, low lr, early stop on CV), a voice encoder (WeSpeaker r34/r293 on
  VoxCeleb/VoxBlink2 audio only; needs an audio dump first, Bengali-LID clips excluded).
- Protocol per candidate: two regularised variants, at most 30 min each, early stopping on CV, same head and scoring
  as frozen. Stop rule: if neither beats frozen on both CV and estimator (3-seed mean), drop the candidate.

## Stage E: assembly and freeze
- Ensemble of the best frozen and fine-tuned systems (fixed weights from CV), `flag.eval_phase` backend, dry run,
  declarations and system description. Freeze before eval lists arrive (11 Nov).

## Cost estimate
A: 0.5 day. B + C: 1 to 1.5 days (mostly 1-min runs and probes). D: 0.5 day per encoder. E: 1 day.
