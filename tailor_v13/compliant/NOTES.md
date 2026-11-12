# tailor_v13/compliant: a compliant follow-up to tailor_v13 §11 (started 2026-11-12 19:50)

USER 2026-11-12: "Start experimenting with a bit compliant version"; do not touch the FAQ docs, do not modify committed
files. Everything here is new files only.

Rule (USER 2026-11-12 20:50, replaces the first draft that judged on the eval-like benchmark: "MUST use eval est"):
- The judge is the eval estimator (`ground_truth_v0/eval/`), reported as "eval estimator, not CodaBench".
- It only RANKS finished, predefined candidates (lever families, member compositions). Nothing is fitted on its
  labels: no weights from a search, no per-cell parameters, no eval-set statistics (z-scoring). Members are combined by
  plain mean; member sets may differ per track (gender / no_gender), never per language.
- The submitted system is trained on permitted data only, scores every pair on its own, fixed scoring.
- Noted to the user once: the organisers' FAQ also says the final eval system must not be selected on eval results;
  the user accepts that risk.
- The eval-like benchmark (sections A-B) stays as a second opinion; it disagrees with the eval estimator on the v13
  families (C).

## A. v13 §11 families on the benchmark (`bench.py`, `bench_A.csv`)
Fold runs k1-k4 of the v13 configs, 3 seeds each; p032 = its 8 member kinds (fold runs). Mean EER over 4 folds x 8 draws.
| candidate | FLAG ng | MAV-unheard ng | FLAG gender | MAV-unheard gender | overall |
|---|---:|---:|---:|---:|---:|
| p032 | 15.06 | 9.60 | 23.56 | 15.40 | 15.90 |
| al618 (p032 kinds + aud24 l6/l18) | 14.71 | 9.64 | 23.51 | 15.57 | 15.86 |
| sg_al618 | 14.86 | 10.58 | 22.83 | 17.17 | 16.36 |
| sg_flag_sa | 15.97 | 11.24 | 23.61 | 17.04 | 16.97 |
| mlp_sg_al618 | 19.10 | 11.58 | 27.10 | 17.40 | 18.80 |
| p032 + al618 + sg3, equal | 14.90 | 9.58 | 23.24 | 15.50 | 15.81 |
| per-track group weights, out-of-fold | 15.03 | 9.96 | 22.94 | 15.64 | 15.89 |
(p032 cues; the sg configs' own cues, age off on gender lists, give the same picture.)
- The §11 "breakthrough" does not reproduce on held-out eval-shaped lists: the MLP tower that read 18.36 on eval
  gender/English is the worst family here on FLAG gender (27.1). The sg families gain ~0.7 on FLAG gender and lose
  ~1.7 on unheard gender. The eval-estimator gains came from selection and per-cell fitting on the eval labels.
- Per-track weights fitted out of fold do not beat the equal p032 mean; the fitted weights differ between the two fold
  splits (unstable).

## B. Controlled lever sweep (`sweep_wg.sh`, `fam_eval.py`, `fam_eval.csv`)
One change against p032's best member kind (`p2r1_fn_r100_clip_l12_g_peg_g09`, and `_g_pemg` where noted), folds 1-4,
3 seeds; d = variant - baseline, paired over 32 list sets; negative = helps.
| family | change | d | se | FLAG ng | MAV ng | FLAG g | MAV g |
|---|---|---:|---:|---:|---:|---:|---:|
| wg05 | model.w_wg 0.5 (intra-gender InfoNCE term) | +0.11 | 0.05 | +0.31 | +0.03 | 0.00 | +0.11 |
| wg1 | model.w_wg 1.0 | +0.15 | 0.05 | +0.39 | +0.03 | +0.03 | +0.14 |
| steps6k (g_peg) | train.steps 6000 (was 4000) | -0.16 | 0.06 | +0.01 | -0.31 | -0.01 | -0.33 |
| steps6k (g_pemg) | train.steps 6000 | -0.12 | 0.06 | -0.13 | -0.11 | -0.01 | -0.21 |
- The intra-gender loss is negative, also on the gender cells it was meant for.
- Longer training helps on both face sets, mostly on the unheard (MAV) cells.
- Eval estimator on the same families (4 fold runs mean, `eval_fam.py`, `eval_fam.csv`; baseline 22.28 g_peg /
  21.94 g_pemg): wg05 +0.22, wg1 +0.19, steps6k +0.49 / +0.05. All ties; the benchmark and the estimator disagree on
  steps6k. Sweep stopped (wg1hard trained, not read; the steps8k / late / region runs not started).

## C. v13 families and predefined plain-mean compositions on the eval estimator (`compose.py`, `compose.csv`)
Fold runs as proxies (each member = mean of 4 fold runs x 3 seeds), eval estimator, not CodaBench.
| composition | ng_en | ng_bn | g_en | g_bn | eval est |
|---|---:|---:|---:|---:|---:|
| p032 members | 17.68 | 14.85 | 30.62 | 27.15 | 22.58 |
| al618 members | 16.67 | 13.12 | 30.43 | 27.04 | 21.82 |
| sg_al618 | 17.01 | 13.86 | 25.84 | 25.76 | 20.62 |
| mlp_sg_al618 | 13.92 | 18.59 | 18.84 | 29.92 | 20.32 |
| sg_al618 + mlp_sg | 15.15 | 14.82 | 21.05 | 27.32 | 19.58 |
| track: ng p032 block + sg3 / g sg + mlp | 15.66 | 14.11 | 21.05 | 27.32 | 19.54 |
| track: ng sg3 / g sg + mlp | 15.98 | 14.85 | 21.05 | 27.32 | 19.80 |
| p032 block + sg + mlp | 14.65 | 13.61 | 24.40 | 26.76 | 19.86 |
- On the eval estimator the v13 families beat p032's kinds even as 4-fold means (no best-fold picking), by about
  1.5-2 points each; sg + mlp is about 3 points better than p032. The benchmark (A) does not show this.
- w_wg alone on the p032 kind does nothing (B), so the gain comes from the v13 bundle (InfoNCE, aud24 l6/l18 +
  emotion voice blocks, FaRL / CLIP-H / PE-L faces, same-gender hard batches, FLAG-heavy late phase, w_wg, MLP tower).

## D. Frozen candidates (`train_full.sh`, `freeze_score.sh`; systems in `tailor_data/systems/`, zips
`subs/eval/compliant/`, dev `subs/v13_dev/compliant/`)
_full runs = fold-1 config, holdout off, 6 seeds. Every member scored with its own config, plain mean, no flip.
| system | members | eval est | dev est | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| p032 (reference; eval CodaBench 22.86) | | 22.44 | 15.91 | 18.04 | 13.86 | 29.95 | 27.89 |
| cand_c1_sgmlp | sg_full + mlp_full | 21.03 | 17.92 | 16.67 | 15.83 | 23.44 | 28.17 |
| **cand_c3_bag** | sg + mlp, each k1-k4 + full (10 runs) | **19.92** | 17.80 | 15.66 | 14.60 | 22.01 | 27.42 |
| cand_c4_bag_trk | ng adds sg_flag_sa bag | 20.07 | 17.76 | 15.98 | 14.85 | 22.01 | 27.42 |
- Single runs on the eval estimator spread by about +-1 (sg_al618 folds 19.5-21.9, full 20.8). The MLP full run
  (22.32) is worse than every MLP fold run (20.2-21.4); its 4-fold bag reads 20.32. Bagging over fold training sets
  helps the high-variance MLP tower. A bag of fold models is a compliant system (each model trained on permitted data,
  plain mean).
- cand_c3_bag verified: rescore exact (zip diff 0.0).
| cand_c5_bag2 | c3 + split-seed-1 folds k1-k4 of both (18 runs) | 19.77 | 18.02 | 15.98 | 15.10 | 20.57 | 27.42 |
| cand_c3_bag_flip | c3 with face flip averaging | 19.92 | 17.81 | 15.66 | 14.57 | 22.01 | 27.42 |
- Second split-seed bag (`train_bag.sh`, SPLIT=1): -0.15, a tie; bagging saturates at one split. Face flip: tie.
- UPLOAD CANDIDATE (compliant, plain mean, nothing fitted on eval labels): `subs/eval/compliant/cand_c3_bag.zip`
  (system `tailor_data/systems/cand_c3_bag`, 10 member runs, verified). Eval estimator 19.92 vs p032 22.44 (-2.52);
  dev estimator 17.80 vs 15.91 (+1.89: the dev-era judge would have rejected it).
- Weakest cell: gender/Bangla 27.4. sg_al618 alone reads 25.8 there, the MLP 29.9; the cells cannot be separated
  without a language switch, so the gender track keeps both.

## E. sg_al618 variants aimed at the weak cells (PRE-REGISTERED 2026-11-12 22:45, before any reading)
One change each on the sg_al618 config, folds 1-4, 3 seeds (`sweep_sg.sh`): peg (PE-Core L -> G face), siglip (loss),
wg0 (w_wg 1 -> 0), mav (MAV-Celeb share 0.05 -> 0.1 main, 0 -> 0.1 late), steps6k. Read: 4-fold mean on the eval
estimator vs sg_al618 (20.62, g_bn 25.76), alone and as sg-slot replacement in sg + mlp (fold proxy 19.58).
A family enters the system only if it beats sg_al618 by >= 0.5 (the tie band), in the composition.
Scoring-only switches on existing runs (no retrain): degender on gender lists, age cue on gender lists (0.06).
- E2 scoring switches on the existing fold runs (`switches.py`, `switches.csv`), sg + mlp fold proxy, eval est:
  own 19.58; degender on gender lists 20.42 (+0.84); age cue on gender lists 19.85 (+0.27); p032's age confidence
  19.41 (-0.17, tie); full p032 scoring 20.18 (+0.60); no cues 19.90 (+0.32). The members' own scoring stays.
- E readings so far (4-fold mean, eval est; alone d / in sg + mlp d): peg -0.24 / -0.11, siglip +0.44 / -0.21,
  wg0 -0.13 / -0.40, mav -0.43 / -0.38 (mav moves g_bn 27.32 -> 26.48). None passes the 0.5 bar alone.
- ADDED TO THE PRE-REGISTRATION 2026-11-13 00:05 (before steps6k is read): E3 = sg slot as the plain mean of
  sg_al618 and all its variants (peg, siglip, wg0, mav, steps6k), composition with mlp; same 0.5 bar.
- E final (`e_eval.csv`, `e3.csv`): steps6k -0.01 / +0.19. E3 sg-variant bag: alone 20.64 (sg 20.62), with mlp 19.24
  vs 19.58 (-0.34). NOTHING in E passes the 0.5 bar; all variants are ties within -0.4 / +0.4. cand_c3_bag stays the
  upload candidate. The sg slot is saturated: variants and their bag move it by < 0.4.

## F. Real eval-phase CodaBench (relayed by the user 2026-11-13; full record `codabench_eval.csv`)
| zip | ng_en | ng_bn | g_en | g_bn | CodaBench | eval est | est - CodaBench |
|---|---:|---:|---:|---:|---:|---:|---:|
| **cand_c3_bag** | 16.33 | 14.96 | 21.15 | 27.65 | **20.02** | 19.92 | -0.10 |
| ens__greedy_eval_start5 | 15.82 | 14.71 | 25.00 | 25.98 | 20.38 | 20.12 | -0.26 |
| p032 (2026-11-11) | | | | | 22.86 | 22.44 | -0.42 |
| al618 (2026-11-11) | | | | | 22.25 | 21.96 | -0.29 |
- BEST eval CodaBench: cand_c3_bag 20.02 (-2.84 vs p032 22.86, -2.23 vs the previous best al618 22.25).
- The eval estimator holds: optimistic by 0.10-0.42 on every upload, ranking right. Per cell for c3: est 15.66 /
  14.60 / 22.01 / 27.42 vs real 16.33 / 14.96 / 21.15 / 27.65 (cells within 0.9).
- ens__greedy_eval_start5 = plain mean of two fold runs (fn_r100_clip g_peg noregion k1 + g_pemg al618 k3), picked by
  a greedy search over 670 heads on the eval-estimator labels; worse than c3 on CodaBench by 0.36 although both read
  ~20 on the estimator. Its member choice is heavier eval-label selection than c3's.
- Uploads used in the eval phase: at least 6 (round 2 zips 6_noage / 7_age_ng_only / 8_all44: results not recorded).
