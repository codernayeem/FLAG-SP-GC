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
