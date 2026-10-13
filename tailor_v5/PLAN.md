# tailor_v5: what each training distribution does, and new methods for a paper (started 2026-10-11)

CLOSED 2026-10-13 (USER: wrap up v5). Best CodaBench p023 17.14 (SigLIP loss, section D); before it p022 17.42,
p021 17.69. A, B1, B2, B4, B5, C1, D done; closing summary at the end of `NOTES.md`. Not done: A2 region-transfer
matrix (waits for more fetched regions).

Start point: p020 (`tailor_v2/SYSTEMS.md`), CodaBench 17.83 (ng_en 14.09, ng_bn 14.51, g_en 19.96, g_bn 22.75),
estimator 21.29, holdout CV 16.55. p019 17.90: v4 (3.6x more South Asian VoxBlink2 speakers) was a tie.

User goals (2026-10-11):
- Find out which training distribution moves which EER cell (extensive experiments).
- Pull more VoxBlink2, other languages too (fetch restarted 2026-10-11 22:18: every non-Bengali language, round-robin
  over languages, 2 clips per speaker, `tailor_v0/youtube_supervisor.sh`).
- Something novel, for a full conference paper (not only the 2-page challenge description).
- Archive (E: password zip) only for a CodaBench gain of 1-2+ points confirmed by the user.

Code: tailor_v2 library with `TV_ROOT=tailor_v5`; `probe.py` (2 probe heads + their family per variant, seeds 0-2),
`make_sweeps.py` (writes `sweeps/*.yaml`), `queue.sh` (runs sweeps one after another). Snapshot s2 stays fixed
(`rows_snapshot={voxblink2: {voice: 32326, face: 32569}}`) so the running fetch does not leak into the study.

## A. Data attribution (`sweeps/a_data.yaml`, 20 runs; id sets `tailor_data/work/idsets/v5/`)
- `ref`: p020 recipe. `loo_<g>`: leave one group out (flag, mavv1, mavv3, vox2dev, vox2test, voxblink2, sa, savb).
- `n750 / n1500 / n3000`: South Asian VoxBlink2 scaling (nested random subsets; ref = 6,190; loo_savb = 0).
- `reg_<t>`: one target group of 455 identities (share 0.2, late 0.5), all other South Asian ids excluded: VoxCeleb2
  South Asian, VoxBlink2 Hindi / Urdu / Dravidian (ta te ml kn) / other South Asian (ne mr pa si gu sd), and controls
  (random non-South-Asian VoxBlink2, random non-South-Asian VoxCeleb2 dev); `reg_nosa` = no target group.
- Read per cell: CV (FLAG heard, MAV heard/unheard, Vox unheard; gender and no_gender) and estimator (ng_en, ng_bn,
  g_en, g_bn). Question for the paper: is the gain from the speakers' region (appearance-voice statistics of the
  target population) or from the language they speak, and how does it scale?
- A2 (after the fetch has other regions): equal-size groups per world region (East Asia, South-East Asia, Middle
  East/North Africa, Latin America/Iberia, Europe, Sub-Saharan Africa) as targets: a region-transfer matrix.

## B. Methods
- B1 voice NAP (`model.nap={k, mode}`, `tv2.train.fill_nap`): project out of every voice encoder block the top-k
  directions of the within-speaker LANGUAGE shift (an identity's English clips minus its non-English clips; 2,350
  multilingual training identities). Controls: same-language session halves (`mode: session`), random directions
  (`mode: random`). Classic NAP (speaker verification channel compensation) applied to cross-lingual face-voice
  matching; fixed training-only statistics, saved in the model (frozen systems apply it). `sweeps/b_nap.yaml`.
  STATUS: DONE, negative (EST +0.7 to +1.6; random directions neutral): language information in the voice helps.
- B2 cross-modal cohort AS-norm (`score.asnorm={cohort: protos, ids, scale}`): DONE, negative (below).
- B3 adversarial language removal on the voice tower output (gradient reversal on language labels) vs NAP.
  STATUS: dropped (B1 shows the language directions are useful, not nuisance).
- B4 analysis: how much of each cell an attribute-only scorer (gender, age agreement) explains; the residual is
  identity-specific face-voice association.
  STATUS: DONE (`b4_attr.py`, `b4_cues.py`): attributes alone EST 34.55; system EER on attribute-matched negatives
  ~31 vs ~14; the age cue hurts the Bangla lists -> p022 (age cue only on English lists), CodaBench 17.42.
- B5 (needs a USER GO: weights only from wenet.org.cn, not HF/GitHub): VoxBlink2-pretrained speaker encoders
  (WeSpeaker SimAM-ResNet34/100, also VoxCeleb2-fine-tuned versions; listed in
  https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md). Organisers allow audio encoders pretrained on
  VoxBlink2. Expected to help the unheard (Bangla) cells most.
  STATUS: DONE (USER GO 2026-10-11; fetched from the WeSpeaker ModelScope hub, sha256-pinned): SimAM-ResNet100 and
  its VoxCeleb2-fine-tuned version. Adding one: CV -0.5 to -0.9, estimator tie -> p021 (fine-tuned added), CodaBench 17.69.

## D. Fusion and loss study (USER REQUEST 2026-10-13; DONE 2026-10-13: SigLIP -> p023 CodaBench 17.14, NOTES D0-D3)
"For the best head + data combo, try 10-20 advanced fusion / loss techniques, see which have potential, verify them;
past techniques too, now that there is more data and better encoders." The PC is shared, so everything is prepared
to run unattended in one command: `nohup bash tailor_v5/sweeps/chain_d.sh > tailor_v5/runs/chain_d.out 2>&1 &`.
- Base: the p022 recipe (no MAV v3, + vb2_samr100ft, age cue on English lists), probe heads a + b, seeds 0-2.
- 27 variants (`make_sweeps.py` D_VARIANTS, options in the `tv2.train` docstring, defaults unchanged, old checkpoints
  load unchanged, `tests/test_heads.py`):
  - encoder fusion: block dropout, learned block weights, residual adapter, late fusion of per-encoder projections
    (+ per-block auxiliary loss), input-dependent gated fusion, attention over encoder tokens;
  - objective: sigmoid loss (SigLIP), learned temperature, additive margin, hard-negative reweighting, label smoothing,
    identity-proxy AAM, intra-modal SupCon, cross-modal relation distillation (a tower's batch similarity structure
    follows the other modality's fixed input similarities) and its same-modality control, uniformity, gender
    adversary;
  - procedure: cross-batch memory, mixed synthetic identities (mixup of face and voice with the same weight), EMA;
  - past techniques on today's data: tau 0.04 + dim 128, hard batches, FLAG augmented copies, MLP, 8k steps, batch 1024.
- Pre-registered selection (`d_select.py`): z = dCV/0.15 + dEST/0.35 against the same-seed reference; confirm the best
  (at most 5) with seeds 10-14; winners combined (compatible settings only); the best goes into the fam6 family
  (holdout + full, `sweeps/f_d.sh`); score-level fusion of the members with CV-only weights (`d_scorefuse.py`).
- Outputs: `analysis/d_study.md`, `analysis/d_scorefuse.md`, `runs/chain_d.out`. Nothing is uploaded or frozen
  automatically.
