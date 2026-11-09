# tailor_v11 notes

Reference p031 = holdout CV 15.16 / new dev estimator full 16.18 / CodaBench 15.97. All estimator numbers below are the
new dev estimator (`ground_truth_v0/new`), not CodaBench. USER 2026-11-03: start; no new giant encoder for now.

## Step 0: freeze p031 with a flip path (running)
- `tv2/flip.py`: flip store, `tta_features`, GPU extraction that appends missing faces (moved out of
  `tailor_v10/flip_extract.py` / `flip_score.py`, which import it now). `tv2.system freeze --face-flip`; `score` uses
  the flipped features and refuses when a face lacks them; `verify` compares members with their `_flipb` twins.
- Tests: `tests/test_flip.py` (block math, arcface and attribute blocks unchanged, identity flip = plain features,
  append-only store, missing faces refused, mirroring of both encoder inputs).
- `sweeps/v11_s0_freeze.sh`: freeze `p031_fam8_pg_s6_flip`, verify vs `subs/tailor_v10_fam8_pg_s6_flip_full.zip`,
  dev dry run through the eval path (flipped embeddings from the `lists_devdry` files, then tv2.evallists).

## Step A: p031 + agecon (p028 settings unchanged): NEGATIVE
`agecon_flip.py` (CPU, 2 min), `runs/agecon_flip.csv`:
| | CV | new hold | new full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p031 (reconstructed; logged 15.16 / 16.18) | 15.16 | 16.73 | 16.18 | 12.55 | 13.22 | 17.83 | 21.14 |
| + agecon FIXED (V, s0 8, a_ng 0.06, a_g 0.075) | 15.11 | 16.77 | 16.25 | 12.75 | 12.68 | 18.42 | 21.14 |
| diag: a_g 0.075 only, no confidence | 15.11 | 16.74 | 16.30 | 12.55 | 13.22 | 18.03 | 21.41 |
| diag: confidence s0 8 only, p031 weights | 15.21 | 16.71 | 15.91 | 12.75 | 12.68 | 17.81 | 20.41 |
- The pre-registered setting fails (full +0.06). The extra gender-list age weight (a_g 0.075) is what hurts with the
  giant members; the confidence weighting alone reads -0.27 on the full run (all on Bangla: ng_bn -0.54, g_bn -0.73)
  but -0.02 on the holdout runs and CV +0.05. It was picked post hoc from three variants: at most an upload candidate.
  The rule is language-blind (per pair, training-only models). Checked: the three voice-age estimates do NOT disagree
  more on Bangla dev voices (unique voices, spread median 2.20 y Bangla vs 2.41 y English; mean weight 0.90 vs 0.89),
  so the Bangla-only gain has no simple explanation; treat it as less certain than the flip.
- Seed halves (full / holdout runs / CV, p031 -> confidence only): seeds 0-2 16.33 -> 15.98 / 16.76 -> 16.66 /
  15.12 -> 15.12; seeds 3-5 16.28 -> 16.01 / 16.59 -> 16.79 / 15.21 -> 15.16. The full-run gain holds on both halves
  (-0.34, -0.27); the holdout runs disagree (-0.10, +0.20). Frozen as `cand_p031_conf` (`sweeps/v11_a_conf_freeze.sh`:
  p031 + `age_agree.conf.s0 8`, cue weights unchanged), zip `subs/tailor_v11_p031_conf_full.zip`. Upload candidate.
- **CodaBench 2026-11-08 (relayed by the user): p032 = 15.74** (12.50 / 12.52 / 17.92 / 20.03), gain 0.23 over p031
  (predicted 0.27), all on the Bangla lists as the estimator said. NEW BEST.

## Step F: flip averaging of the face attribute models: NEGATIVE
`attr_flip.py` (GPU 6 min for 14,201 faces; parity on unflipped images: MiVOLO age exact, P(male) 2e-4; insightface
P(male) 2e-4, age 0.03 y). Cues recomputed with face age and/or face P(male) = mean of original and mirrored estimate
(voice side and training statistics unchanged); `runs/attr_flip.csv`:
| face attributes averaged | agecon (FIXED) | CV | new hold | new full |
|---|---|---:|---:|---:|
| none (p031) | no | 15.16 | 16.73 | 16.18 |
| age | no | 15.22 | 16.78 | 16.38 |
| P(male) | no | 15.16 | 16.73 | 16.18 |
| both | no | 15.22 | 16.78 | 16.38 |
| none / age / P(male) / both | yes | 15.11 / 15.11 / 15.11 / 15.11 | 16.77 / 16.62 / 16.77 / 16.62 | 16.25 / 16.17 / 16.27 / 16.20 |
- P(male) hardly moves under mirroring (identical EERs). The averaged face age makes the age cue worse (+0.19 full);
  the voice->face age map was fitted on unaveraged training-face ages, which may be why. Closed.

## Step E: 4 fixed face views (orig, flip, centre zoom 90%, its mirror): NEGATIVE on the estimator
`views.py` (GPU extract 14,201 faces x 8 encoders, ~70 min; parity of the unzoomed path 1.0000 on every encoder; median
cosine of a view to the original 0.86-0.97, lowest vggface_fc7 mirror 0.855). Each face block = L2(sum of the 4 L2
views) (arcface_r100 unchanged), same 32 member runs rescored on CPU, `runs/views.csv`, zips `runs/e_flipb_full.zip`,
`runs/e_v4_full.zip`:
| | CV | new hold | new full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p031 (flip, 2 views) | 15.16 | 16.73 | 16.18 | 12.55 | 13.22 | 17.83 | 21.14 |
| 4 views | 14.76 | 16.50 | 16.32 | 12.75 | 13.51 | 18.22 | 20.82 |
| seeds 0-2: 2 -> 4 views | 15.11 -> 14.70 | 16.76 -> 16.54 | 16.33 -> 16.24 | | | | |
| seeds 3-5: 2 -> 4 views | 15.21 -> 14.85 | 16.59 -> 16.48 | 16.28 -> 16.45 | | | | |
- The local CV gain is large and holds on both seed halves (-0.4; every one of the 16 holdout members improves, by 0.04-0.55),
  and the holdout runs read -0.24, but the full-run estimator is +0.14 (halves -0.09 / +0.17): fails the bar (gain >= 0.2).
  The zoom helps on training-domain faces (CV trials come from the training sources) and not on the dev faces. Not a
  candidate. Not frozen; the views store (`tailor_data/work/views/`) is kept for the paper's TTA ablation.

## Step C gate: better ridge voice age: FAILS
`voice_age.py` (CPU), `runs/voice_age.csv`: tv1.attrs.fit_voice_age recipe (training rows, 200k, lam 10) with more voice
encoders, scored on the 502 CV holdout identities (34,634 clips, never in the fit), clip r vs identity-mean MiVOLO face age:
current set 0.849 (MAE 5.06 y), + ecapa2 0.855 (4.96), + ecapa2 + redimnet2_b6 + vb2_samr100ft 0.863 (4.86).
+0.015 < the +0.02 rule, so no agecon rerun. Closed (tailor_v9 step 6 also showed CV-better voice ages hurting Bangla).

## tailor_v11 summary (2026-11-03)
p031 stays the system. One post-hoc upload candidate: `cand_p031_conf` (estimator 15.91 vs 16.18, gain all on Bangla,
holdout runs mixed). Negative: A (FIXED agecon), F (attribute flip), E (zoom views; CV -0.4 but estimator +0.14),
C (gate). B and D (new giant encoders) are on hold by user decision.

## Step B: OpenCLIP ViT-bigG/14 LAION-2B face encoder (`clip_bigg14`, pass fgen7): NEGATIVE
USER 2026-11-03 "Start B". `tailor_v0/tailor/general7.py` (timm `vit_gigantic_patch14_clip_224.laion2b` @ 074c3d78,
apache-2.0), all 15 face sources (GPU 4.5 h; a PC restart killed the sweep at 02:31 during member 3, resumed 16:57, the
partial run dir kept as `*.dead_reboot`). Members g_bg = g_pemg configs with metaclip2_g14 -> clip_bigg14, seeds 0-2,
holdout + full; flip parity 1.0000; all scored with flip. `bigg.py`, `runs/bigg.csv`, zips `runs/b_*_full.zip`:
| 3 seeds, flip | CV | new hold | new full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p031 3-seed twin (g_peg + g_pemg) | 15.12 | 16.76 | 16.33 | 12.65 | 12.96 | 18.42 | 21.27 |
| fam12_bg (g_peg + g_pemg + g_bg) | 15.20 | 16.75 | 16.78 | 13.14 | 13.51 | 19.23 | 21.23 |
| fam8_bg (g_peg + g_bg) | 15.31 | 17.08 | 17.14 | 13.25 | 14.22 | 18.85 | 22.22 |
| diag: g_pemg alone | 15.27 | 17.13 | 16.80 | 12.94 | 13.22 | 19.67 | 21.37 |
| diag: g_bg alone | 15.56 | 17.18 | 17.27 | 13.86 | 13.94 | 19.88 | 21.41 |
- Fails clearly: adding bigG costs +0.45 on the full run, replacing MetaCLIP2-G +0.81; the g_bg variant alone is worse
  than g_pemg on CV (+0.29) and on the estimator (+0.47). Not frozen. Like SigLIP2-G (tailor_v10 step 7), a LAION /
  English giant does not add to PE-Core G + MetaCLIP2-G (worldwide data). Step D (another giant) loses its prior.

## Pruning study, phase 1 (2026-11-04, USER "Do extensive pruning test. Get some real insights"): CPU, no training
`prune.py`, `runs/prune.out`, `runs/prune_{subsets,shapley,seeds,cues}.csv`. Pool = p031 (8 configs = 4 head kinds x
{g_peg (PE-Core G), g_pemg (PE-Core L + MetaCLIP2-G)} x 6 seeds, flip), exact rescoring from per-seed sims (p031
reconstructed: 15.16 / 16.73 / 16.18). All estimator numbers = new dev estimator, not CodaBench.
| configs in the mean | n subsets | CV mean | full mean | full best | full worst |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 15.75 | 17.73 | 17.04 | 18.88 |
| 2 | 28 | 15.41 | 17.08 | 16.53 | 18.45 |
| 4 | 70 | 15.22 | 16.68 | 16.27 | 17.08 |
| 6 | 28 | 15.19 | 16.56 | 16.31 | 16.78 |
| 7 | 8 | 15.21 | 16.42 | 16.24 | 16.64 |
| 8 (p031) | 1 | 15.16 | 16.18 | | |
Shapley value of each config on the full-run estimator (EER points, negative = helps), cells ng_en / ng_bn / g_en / g_bn:
| config | alone CV / full | Shapley full | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|
| r100_clip/g_peg | 15.14 / 17.25 | -0.24 | -0.33 | +0.13 | -0.83 | +0.05 |
| r100_fc7/g_peg | 15.50 / 17.10 | -0.28 | -0.35 | +0.08 | -0.73 | -0.11 |
| mlp/g_peg | 15.91 / 18.78 | -0.25 | +0.03 | -0.48 | -0.02 | -0.55 |
| farl/g_peg | 16.40 / 18.22 | -0.14 | -0.16 | +0.06 | -0.32 | -0.13 |
| r100_clip/g_pemg | 15.36 / 17.04 | -0.26 | -0.39 | -0.12 | -0.39 | -0.13 |
| r100_fc7/g_pemg | 15.53 / 17.27 | -0.28 | -0.28 | -0.24 | -0.41 | -0.17 |
| mlp/g_pemg | 15.81 / 18.88 | -0.09 | +0.09 | -0.60 | +0.61 | -0.47 |
| farl/g_pemg | 16.38 / 17.27 | -0.22 | -0.22 | -0.25 | -0.08 | -0.34 |
Group drops (full / cells): kind mlp 16.66 (ng_bn +1.01, g_bn +0.92, g_en -0.21); kind farl 16.68 (CV 14.90, best CV
of any drop); kind r100_fc7 16.63; kind r100_clip 16.44; variant g_peg 16.68 (g_en +1.84); variant g_pemg 16.61
(ng_bn +0.58, g_bn +0.81). Cues on p031: no age cue 17.10 (g_en +2.01, g_bn +1.19, ng cells -0.1/-0.4); no gender cue
16.43 (ng_en +0.98); heads only 17.22; cues alone 30.95 (below the FOP baseline 36.9); doubling either weight hurts
(16.61 / 17.93); age cue on gender lists only 16.30 (ng_en +0.59, ng_bn -0.12). Seeds (8 configs): 1 seed 16.44 (16.33-16.56), 3 seeds 16.33, 6 seeds 16.18.
Insights:
1. Nothing can be pruned. All 8 configs have negative Shapley values; p031 is the best of the 255 subsets on the
   full-run reading, and the curve is still falling at 8 configs (7 -> 8: -0.23 on average). The ensemble is not
   saturated in configs; it is saturated in encoders (B, SigLIP2-G: new giants alone are weaker, so they dilute).
2. Diversity beats seeds: 8 configs x 1 seed (8 heads) 16.44 beats 4 configs x 6 seeds (24 heads) 16.68 on average.
   New members should differ in head form or input set, not in seed.
3. The members specialise by cell. The MLP kind (the only non-linear head; no ArcFace) is the weakest alone (18.8)
   but carries the Bangla cells (drop: ng_bn +1.0, g_bn +0.9) and hurts English-gender. The linear ArcFace kinds
   (r100_*) carry the English cells and slightly hurt Bangla. PE-Core G carries English-gender (+1.8 when dropped);
   MetaCLIP2-G (worldwide data) carries Bangla (+0.6 / +0.8).
4. CV is a poor selector of members: Spearman CV vs full-run over 255 subsets 0.30; the best subset by CV reads 16.92
   on the full run (+0.74 vs p031); dropping FaRL gives the best CV (14.90) and +0.50 on the full run. The
   holdout-run estimator reading is a better selector (Spearman 0.68, its top 10 average 16.46). The full-run subset
   ranking is reproducible across independent seed halves (Spearman 0.81), so it is a property of the dev data
   (domain), not seed noise: CV (training-domain identities, no Bangla speech) misses what helps on dev.
5. The age cue is worth ~0.9 points, mostly on the gender lists (same-gender negatives: g_en -2.0, g_bn -1.2). On the
   no_gender lists it helps English (ng_en 13.14 -> 12.55) and slightly hurts Bangla (13.10 -> 13.22), the same
   English/Bangla split as in tailor_v5 B4. The gender cue is worth ~0.25 (ng_en only). Both weights sit near their
   optimum (x2 hurts).

## Pruning study, phase 2 (2026-11-05): leave-one-encoder-out with retraining (`encdrop.py`, `sweeps/v11_p2_encdrop.sh`)
Pool = the 4 g_pemg configs of p031, seeds 0-2, flip; each drop retrains every config holding the encoder (1-4 configs);
`runs/encdrop.csv`. Two PC stops (2026-11-04 18:24, WSL disk full: `tv1/cache` banks, see disk notes) and a resume;
partial run dirs kept as `*.dead_stop`. Each drop's bank files are deleted after its runs (encdrop.py cleanup).
Changes vs the reference (EER points; + = worse without the encoder = the encoder helps); noise floor = the same family
with seeds 3-5: CV 0.03, holdout-run 0.30, full 0.28, cells up to 0.6:
| dropped | configs retrained | d CV | d hold | d full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| facenet | 4 | +0.25 | -0.18 | -0.28 | 0.00 | -0.12 | -0.64 | -0.37 |
| arcface_r100 | 2 | +0.55 | +0.31 | +0.10 | +0.20 | +0.29 | +0.17 | -0.23 |
| vggface_fc7 | 2 | -0.05 | -0.13 | +0.21 | 0.00 | +0.44 | -0.04 | +0.41 |
| clip_vitl14 | 3 | -0.03 | -0.44 | -0.17 | -0.49 | 0.00 | -0.21 | 0.00 |
| pe_core_l14 | 4 | +0.06 | -0.08 | -0.01 | -0.09 | +0.29 | -0.82 | +0.58 |
| metaclip2_g14 | 4 | +0.14 | +0.03 | +0.08 | +0.78 | +0.14 | -0.64 | +0.04 |
| farl_b16 | 1 | -0.01 | +0.22 | +0.24 | +0.20 | +0.14 | +0.17 | +0.45 |
| clip_vith14 | 1 | -0.07 | +0.02 | -0.03 | +0.11 | 0.00 | -0.41 | +0.18 |
| wespeaker_r293 | 4 | +0.09 | +0.05 | -0.05 | 0.00 | +0.43 | -0.82 | +0.18 |
| ecapa_sb | 4 | +0.17 | 0.00 | +0.02 | +0.20 | +0.29 | -0.44 | +0.04 |
| **wespeaker_r34** | 4 | **-0.21** | **-0.20** | **-0.67** | -0.59 | -0.29 | -1.03 | -0.77 |
| **aud24_l12** | 4 | -0.18 | **+0.78** | **+1.18** | +1.32 | +1.15 | +1.84 | +0.41 |
| vb2_samr100ft | 4 | +0.31 | +0.25 | +0.09 | +0.20 | 0.00 | +0.17 | 0.00 |
Insights:
1. The most valuable input on dev is a paralinguistic voice feature, not a speaker encoder: aud24_l12 (layer 12 of the
   audeering wav2vec2 24-layer age/gender model). Without it the dev estimator is +1.2 worse on the full run, +0.8 on
   the holdout run, on all four cells. CV says the opposite (-0.18): the third case (with FaRL, zoom views) where CV
   and dev disagree in sign. Whatever aud24 encodes beyond age and gender transfers to Bangla speech.
2. WeSpeaker r34 HURTS: dropping it improves all three readings (CV -0.21 = 7x its noise, holdout-run -0.20,
   full -0.67 = 2.4x noise) and every cell. The speaker encoders are redundant with each other (r293 and ecapa_sb
   are neutral too); r34 is the weakest of three similar ResNet speaker models and costs capacity.
3. Face side: ArcFace (CV +0.55) and VoxBlink2 WeSpeaker (+0.31) matter most on CV; on dev FaRL and VGGFace fc7 help
   the Bangla cells (+0.4); CLIP-L and FaceNet read as removable on dev (-0.2 to -0.4) but are needed on CV (FaceNet
   +0.25): not cut. The giants (PE-Core L, MetaCLIP2-G) trade English-gender against Bangla-gender inside one config;
   their value shows at the system level (phase 1: variant drops +0.4 to +0.5).
4. 13 drops tested = multiple comparisons: one apparent gain of 0.67 at a noise floor of 0.28 can be luck. Confirmation
   (fixed now, before running): p031 retrained without wespeaker_r34 on ALL 8 configs x 6 seeds (`sweeps/v11_p3_nor34.sh`);
   the 4 g_peg configs were not part of phase 2, so their change is an independent test. Bar as always vs p031:
   full gain >= 0.2 with CV not worse by > 0.1 = replacement; the g_peg-only family must not be worse.

### Confirmation result (2026-11-05 03:51, `nor34.py`, `runs/nor34.csv`, `runs/v11_p3_nor34.out`): FAILS
p031 retrained without wespeaker_r34 (8 configs x 6 seeds, 32 runs, flip):
| group | CV with -> without r34 | hold | full |
|---|---|---|---|
| all 8 configs x 6 seeds | 15.16 -> 14.99 | 16.73 -> 16.93 | 16.18 -> 16.38 |
| seeds 0-2 / seeds 3-5 | 15.12 -> 14.92 / 15.21 -> 15.08 | 16.76 -> 16.83 / 16.59 -> 16.96 | 16.33 -> 16.23 / 16.28 -> 16.53 |
| g_peg only (independent test) | 15.22 -> 15.08 | 17.28 -> 17.31 | 16.61 -> 16.89 |
| g_pemg only (phase 2's configs, 6 seeds) | 15.26 -> 15.08 | 17.13 -> 17.02 | 16.68 -> 16.16 |
| post hoc: g_peg with r34 + g_pemg without | 15.03 | 16.71 | 16.11 |
- Fails the bar (full +0.19, holdout-run +0.19). The CV gain is real and general (-0.13 to -0.19 in every group), the
  dev gain is not: it reproduces on the MetaCLIP2-G configs (both seed halves) and reverses on the PE-Core G configs
  (the independent test, +0.28). The best post-hoc mix is a tie (-0.07). p031 stays.
- Lesson: the one drop that "won" out of 13 was a config-specific effect, and the independent test caught it. Encoder
  effects interact with the face set (r34 is redundant next to MetaCLIP2-G, useful next to PE-Core G).

### Pruning study: overall conclusions (phases 1-2 + confirmation)
1. p031 cannot be pruned at any level (members, seeds, cues, encoders) without loss on dev; every config and cue helps.
2. Variety of members beats seeds; the member curve is still falling at 8 configs. Next lever, if any: NEW kinds of
   members (other head forms, e.g. more non-linear heads; other input sets), not new giants or more seeds.
3. Members and inputs specialise by cell: Bangla relies on the MLP kind, MetaCLIP2-G, FaRL and VGGFace fc7; English on
   the linear ArcFace kinds and PE-Core G. The paralinguistic aud24_l12 voice feature is the most valuable single input
   on dev (+1.2 without it).
4. CV disagrees with dev on member selection (Spearman 0.30 over 255 subsets) and flips sign on FaRL, aud24, zoom
   views and r34: CV must not pick members or encoders; the holdout-run estimator reading is the better second check.

## After p032, step 1 (2026-11-08, USER "DO 1"): face-side confidence on the age cue: NEGATIVE
`faceconf.py` (CPU), `runs/faceconf.csv`, `runs/v12_1_faceconf.out`. p032's age term x wf, wf = 1/(1+(sf/8)^2), sf =
std of MiVOLO and InsightFace face age (InsightFace mapped to the MiVOLO scale on training identities: 2.67 + 0.90 x,
r 0.836 on identity means). Same formula and s0 as the voice side, fixed before results. New estimator, not CodaBench:
| | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p032 (reconstructed) | 15.21 | 16.71 | 15.91 | 12.75 | 12.68 | 17.81 | 20.41 |
| PRIMARY p032 + face confidence | 15.24 | 16.81 | 16.48 | 13.14 | 13.38 | 18.02 | 21.37 |
| diag: face confidence only | 15.25 | 16.89 | 16.50 | 12.75 | 13.36 | 18.22 | 21.68 |
| diag: joint spread sqrt(sv^2 + sf^2) | 15.23 | 16.78 | 16.44 | 13.05 | 13.38 | 18.03 | 21.27 |
- Worse on every reading, every cell and both seed halves (full 15.98 -> 16.50, 16.01 -> 16.45). The two face-age
  models are unequal (InsightFace much weaker), so their disagreement measures InsightFace error, not face-age
  uncertainty, and the weight (mean 0.85) mutes a good MiVOLO signal. The voice side works because its three
  estimators are of similar quality. Same lesson as step F: leave the MiVOLO face age alone. Closed.

## After p032, step 2 (2026-11-08, USER "Start working. pc is ours"): new MLP member kinds: NEGATIVE
`sweeps/v12_2_mlpkinds.sh`, `mlpkinds.py`. The MLP settings of p2r1_mlp_l12 (p_in 0.5, hidden 1024, p_hidden 0.6) on
the input sets of the 3 linear kinds (mlpr100, mlpfc7r, mlpfarl) x {g_peg, g_pemg} x 6 seeds, holdout + full, flip;
existing banks only, nothing tuned. Fixed before results: PRIMARY = p032 + the 3 new kinds (14 configs x 6 seeds, equal
mean, p032 scoring) is the only family that can replace p032; diagnostics = p032 + one kind, new configs alone, seed
halves. Bar vs p032 (CV 15.21 / full 15.91): full gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 =
upload candidate; holdout reading must not contradict; both seed halves must point the same way.

Result (new estimator, not CodaBench; `runs/mlpkinds.csv`, `runs/v12_2_mlpkinds.out`, 24 runs in 71 min):
| | configs | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REF p032 | 8 | 15.21 | 16.71 | 15.91 | 12.75 | 12.68 | 17.81 | 20.41 |
| PRIMARY p032 + 3 MLP kinds | 14 | 15.10 | 16.29 | 16.29 | 12.55 | 12.93 | 18.85 | 20.82 |
| diag + mlpr100 | 10 | 14.95 | 16.31 | 16.22 | 12.85 | 12.93 | 18.22 | 20.87 |
| diag + mlpfc7r | 10 | 15.02 | 16.36 | 16.23 | 12.65 | 12.68 | 18.62 | 20.96 |
| diag + mlpfarl | 10 | 14.97 | 16.77 | 16.33 | 13.14 | 13.22 | 18.24 | 20.73 |
| diag: 6 new configs alone | 6 | 15.37 | 16.80 | 16.72 | 13.45 | 12.39 | 19.88 | 21.14 |
Seed halves, full: 15.98 -> 16.25 (s012), 16.01 -> 16.30 (s345); hold: 16.66 -> 16.42, 16.79 -> 16.31.
- Fails the bar: full +0.38. The readings split: CV (-0.11) and holdout runs (-0.42) improve, full runs get worse, in
  both seed halves and for every single kind (+0.3 to +0.4); the gender lists carry the loss (g_en +1.0).
- The new kinds gain almost nothing from the full training set (new configs alone: hold 16.80 -> full 16.72), while
  p032's members gain 0.8 (16.71 -> 15.91). Configs checked (holdout false, same snapshot, hidden 1024). The full-run
  reading is the one that tracked CodaBench (lesson 5), so the MLP form on the linear kinds' inputs is closed; the one
  MLP kind of p032 stays the only non-linear member.

## After p032, step 3 (2026-11-08): two more aud24 layers as voice inputs: NEGATIVE (gate)
`sweeps/v12_3_audlayers.sh`, `audlayers.py`. The 8 p032 configs retrained with voice = p032's 5 + aud24_l6 + aud24_l18
(chosen before results, no layer search; one new voice bank). Gate on seeds 0-2 vs p032's seed-0-2 half: full gain
>= 0.1, CV not worse by > 0.1, holdout reading not worse -> seeds 3-5, then the usual 6-seed bar vs p032.
VoxBlink2 had aud24_l6..l18 for only 8,764 rows (extracted 2026-10-08, before the fetch grew): pass vgen2 run again on
voxblink2 (44,353 new items, 0 errors, 9 min; 53,105 rows now). Gate result (new estimator, not CodaBench; `runs/audlayers.csv`):
| seeds 0-2 | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p032 half | 15.12 | 16.66 | 15.98 | 12.65 | 12.54 | 18.02 | 20.73 |
| NEW al618 (replacing) | 14.97 | 16.90 | 16.77 | 13.53 | 13.79 | 18.24 | 21.51 |
| diag: old + new (16 configs) | 15.03 | 16.69 | 16.53 | 13.45 | 13.51 | 18.03 | 21.14 |
- Gate fails: full +0.78, hold +0.24, worse on every cell (Bangla most, ng_bn +1.26); seeds 3-5 not trained. The
  voice bank (5.1 GB) was deleted (cleanup_2026-11-08.txt). l12 alone stays.
- Same split as step 2: CV improves (-0.14) while both dev readings get worse. Since p031, every CV gain has come
  with a dev loss (zoom views, r34 drop, MLP kinds, aud layers): the holdout CV no longer ranks changes of this size.

## After p032, step 4 (2026-11-08, USER "Do 2"): why do new members gain little from full-set training? DONE
`fullgap.py`, `runs/fullgap_members.csv`, `sweeps/v12_4_rep.sh`, `sweeps/v12_4_fresh.sh`. New estimator, not CodaBench.
1. Configs of p032's runs and the retrained ones differ only in the intended keys.
2. Training is bit-exact reproducible: 4 p032 runs retrained unchanged (`*_rep`) give identical sims (max |d| 0). No
   code drift, no nondeterminism.
3. Per member (3-seed mean, flip) the hold -> full gain is small and similar everywhere: p032 0.14, nor34 0.37, MLP
   kinds 0.00, al618 0.10. p032's family gain of 0.80 is an ENSEMBLE effect: its full-run family beats its average
   member by 1.83, its holdout-run family by 1.17; the other groups 0.9-1.2 on both.
4. Member score diversity does not explain it: mean pairwise r of dev sims hold 0.9565 / full 0.9561 (nor34 the same).
5. Hypothesis: selection. p032's composition was chosen over ~10 decisions on the full-run family reading, so part
   of its full-run ensemble gain may be dev luck that was selected in. Test: p032's 8 configs unchanged, fresh seeds
   6-8 (never seen). Readout fixed in fullgap.py (fresh): FRESH full <= 16.30 = structural, >= 16.40 with hold -> full
   gain < 0.4 = selection, else inconclusive.
6. Fresh seeds 6-8 (`runs/fullgap_fresh.csv`, `runs/v12_4_fresh.out`; family = 8 configs x 3 seeds, p032 scoring):
| | CV | hold | full | hold -> full | ensemble gain hold / full |
|---|---:|---:|---:|---:|---:|
| p032 seeds 0-2 | 15.12 | 16.66 | 15.98 | 0.68 | 1.22 / 1.77 |
| p032 seeds 3-5 | 15.16 | 16.79 | 16.01 | 0.78 | 1.10 / 1.72 |
| FRESH seeds 6-8 | 15.41 | 16.60 | 16.24 | 0.37 | 1.29 / 1.47 |
| p032 6 seeds | 15.21 | 16.71 | 15.91 | 0.80 | 1.17 / 1.83 |
| all 9 seeds | 15.23 | 16.69 | 16.12 | 0.57 | 1.20 / 1.62 |
   Readout (fixed before): FRESH full 16.24 <= 16.30 = STRUCTURAL. p032's configs really do ensemble better on full
   runs (fresh 1.47 vs 0.9-1.2 for the other groups); a smaller part (~0.25, fresh vs the halves) looks like luck of
   the runs that were selected, and the fresh seeds are also 0.27 worse on CV, which no dev selection touched.
Conclusions:
- The step 2 / step 3 / nor34 negatives stand: even against a fresh-seed p032 (~16.2) they are tied or worse.
- Seed noise on the 3-seed family CV is ~0.3, not the 0.03 phase 2 measured from one pair of halves. The CV gains of
  steps 2-3 (-0.11, -0.14) are inside it: the "CV better, dev worse" pattern is CV noise, not CV pointing the wrong way.
- Adding seeds 6-8 to p032 makes the full reading worse (15.91 -> 16.12): more seeds do not help (as tailor_v10).
- Expect p032's eval-phase result to be up to ~0.2 worse relative to dev (selection on dev), not more.
- Why p032's configs ensemble better on full runs than the variants tried is not explained by score correlation;
  no cheap lead left. Line closed.

## After p032, step 5 (2026-11-09, USER "Do a" = option 1): a local validation that tracks dev better: NOT ADOPTED
`valcheck.py` (design, cells and adoption rule fixed in its docstring before any result), CPU only: existing
holdout-run models re-scored on new trial lists over the same held-out ids (no retraining). Cells: flag 14 ids / 844
voices, mav_en 38 / 4,051, vox_en 207 / 3,201, mav_un 38 / 3,691, sa_un 133 South Asian ids / 6,000, vox_un 263 / 6,000;
237,870 trials, K = 4 negatives per voice, within-cell negatives. Pool = p032's 8 configs x seed sets s012 / s345 /
s678 + the 6 MLP-kind configs. Benchmark to beat (phase 1): CV ~ hold 0.56, CV ~ full 0.30 (255 subsets).
Result (`runs/valcheck_spearman.csv`, `valcheck_halves.csv`, `valcheck_families.csv`, `v12_5_valcheck.out`). Spearman
with the new dev estimator (not CodaBench), A = 255 subsets s012, B = s345 / s678, C = p032 + MLP-kind subsets (63):
| design | A hold | A full | B s345 hold / full | B s678 hold / full | C s012 hold / full | C s345 hold / full | halves rho |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 current CV | 0.71 | 0.52 | 0.45 / 0.36 | 0.58 / 0.61 | -0.27 / -0.14 | 0.12 / 0.23 | 0.76 |
| V1 V0 cells, big lists | 0.77 | 0.57 | 0.37 / 0.46 | 0.39 / 0.46 | -0.47 / -0.62 | -0.33 / -0.15 | 0.86 |
| V2 English + South Asian | 0.59 | 0.27 | 0.45 / 0.18 | 0.62 / 0.13 | 0.01 / 0.13 | 0.20 / 0.09 | 0.95 |
| V3 all 6 cells | 0.71 | 0.39 | 0.50 / 0.32 | 0.70 / 0.22 | 0.11 / 0.04 | 0.22 / -0.14 | 0.92 |
| V4 FLAG + South Asian | 0.57 | 0.30 | 0.43 / 0.24 | 0.52 / 0.16 | -0.49 / -0.55 | -0.36 / -0.08 | 0.96 |
| diag sa_un alone | 0.33 | 0.07 | 0.27 / 0.02 | 0.39 / -0.07 | -0.38 / 0.02 | -0.02 / 0.02 | 0.99 |
| diag English cells pooled | 0.74 | 0.51 | 0.56 / 0.48 | 0.63 / 0.42 | 0.47 / 0.15 | 0.32 / -0.04 | 0.90 |
(dev targets themselves: halves rho hold 0.76, full 0.82.) A winner V1 fails every confirmation: nothing adopted.
- The South Asian non-English cell is the most stable reading (halves 0.99) and ranks families unrelated to dev
  (rho ~0 with the full reading). Language / ethnicity of the voice is not what the Bangla dev lists measure; the
  FLAG domain (faces and recordings of the challenge data) is, and only 14 held-out FLAG ids exist locally.
- Bigger trial lists make the CV more stable (0.76 -> 0.86) but not more dev-like.
- On member composition (C: adding MLP kinds) every local reading disagrees with dev (rho <= 0.2, often negative):
  this is where CV misleads, the same as steps 2-3.
- Correction to step 4: seed sets agree on CV (all 8 configs, no flip: s012 15.11, s345 15.12) and the fresh s678 is
  worse on CV (15.31) AND on dev full (16.80 vs 16.40 / 16.34): the CV saw the weaker seed draw, so the ~0.3 "CV seed
  noise" read in step 4 was a real seed-quality difference, not noise, and the "run luck" share of p032's full reading
  is smaller than 0.25. Seed-level variation: CV and dev agree; composition changes: they do not.
- A better local check would need more held-out FLAG-domain ids (e.g. K-fold over the 70 FLAG train ids, K
  retrains per candidate). Not started.

## After p032, step 6 (2026-11-09, USER "Go"): holdout-run models as extra members: NEGATIVE
`holdmix.py`, `runs/holdmix.csv`. p032's 16 full-run + 16 holdout-run member runs, equal weight, flip, p032 scoring
(new estimator, not CodaBench): full 16.08 vs p032 15.91 (2:1 weighting 16.03); seed halves 15.98 -> 16.16 and
16.01 -> 16.28. The weaker holdout-run models cost more than their variety adds.

## Step 7 (2026-11-09): robust voice pooling at scoring time: NEGATIVE
`robpool.py` (rule fixed in its docstring): per clip with >= 4 windows, drop the floor(n q) windows least similar to
the clip's own mean (q 0.25 primary, 0.5 diag), window encoders only, on the scored pairs; heads, training rows and cues
unchanged; face flip kept. Check: q = 0 reproduces the stored clip embeddings (max |d| 1.5e-4, fp16). 1,180 of the
dev voices have >= 4 windows; q 0.25 moves them by mean cosine 0.99.

Result (`runs/robpool.csv`, `runs/v12_7_robpool.out`; new estimator, not CodaBench):
| | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p032 | 15.21 | 16.71 | 15.91 | 12.75 | 12.68 | 17.81 | 20.41 |
| PRIMARY q 0.25 | 15.30 | 16.85 | 16.12 | 12.75 | 12.79 | 18.22 | 20.73 |
| diag q 0.5 | 15.33 | 16.94 | 16.29 | 12.94 | 12.79 | 18.42 | 21.00 |
Halves full 15.98 -> 16.09, 16.01 -> 16.37. Worse on every reading, monotone in q: the windows far from the clip mean
carry identity information (or the heads, trained on plain means, want the plain mean). Plain mean stays.

## Step 8 (2026-11-09): late FLAG share 0.3 -> 0.5: TIE (gate not passed)
`flagw.py`, `sweeps/v12_8_flagw.sh`: the 8 p032 configs with the late-phase FLAG share 0.5, other late shares scaled by
0.5/0.7; gate on seeds 0-2 vs p032's half (same rule as step 3).
Gate (`runs/flagw.csv`, `runs/v12_8_flagw.out`; new estimator, not CodaBench; one run hit a transient "CUDA device
busy" error and was rerun, its empty dir kept as `.dead_cuda`):
| seeds 0-2 | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p032 half | 15.12 | 16.66 | 15.98 | 12.65 | 12.54 | 18.02 | 20.73 |
| NEW fl50 | 15.12 | 16.63 | 15.97 | 12.65 | 12.39 | 18.02 | 20.82 |
| diag old + new | 15.13 | 16.63 | 16.01 | 12.65 | 12.54 | 18.02 | 20.82 |
- A tie on every reading (full -0.01, gate needs -0.1): the last-15% FLAG share does not matter between 0.3 and 0.5.
  Seeds 3-5 not trained.

### After p032, steps 1-8: summary (2026-11-08/09)
All negative or ties; p032 (15.74 CodaBench) stays. Closed: face-age confidence, new MLP member kinds, extra aud24
layers, holdout-run members, robust voice pooling, late FLAG share, a new local validation (CV kept). Learned: p032's
full-run advantage is mostly structural (fresh seeds 16.24); local checks agree with dev on seed quality but not on
member composition; only FLAG-domain data predicts dev.
