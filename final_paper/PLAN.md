# FLAG 2027 challenge paper: understanding and drafting plan

Status: draft 1 written 2026-11-29 (see section 7). Deadline: challenge paper 10 Dec 2026 (FLAG 2027 eval plan, timeline).
Format: ICASSP template, 2 pages of content + 1 page of references (the same format as the FAME 2026 papers
in `competition resource/paper/`).

## 1. What we are writing about (from `final_sub/`)

The system is the one in `final_sub/` (package `fvmatch`, `configs/system.yaml`, `checkpoints/model.pt`).

- Frozen encoders. Face: FaceNet, ArcFace R100, FaRL B/16, OpenCLIP H/14, PE-Core L/14, MetaCLIP 2 bigG/14
  (4,864-d after L2 + 1/sqrt(k) concat). Voice: WeSpeaker ResNet-293/34, ECAPA-TDNN, VoxBlink2 SimAM-ResNet-100,
  wav2vec2 age/gender layers 6/12/18, wav2vec2 emotion layer 6 (5,056-d). Attributes for scoring: MiVOLO v2 (face),
  wav2vec2-6 age/gender (voice).
- Trained part: two linear towers (centre, L2, dropout 0.7, linear to 256, L2). Symmetric multi-positive SupCon loss
  (tau 0.05) plus the same loss with same-gender negatives only. Batches of 512 distinct identities with fixed group
  shares; 35% hard batches (an identity and its 63 nearest same-gender identities). AdamW 1e-3, 1,000 updates of a
  4,000-step cosine schedule. About 15 min on one GPU.
- Data: FLAG train (70 ids) + MAV-Celeb v1-v3, VoxCeleb1/2 test, VoxCeleb2 dev, VoxBlink2 non-English subset
  (~15k ids). Bengali clips removed by VoxLingua107 LID (1,321 dropped). Two "South Asian speech" identity groups.
- Scoring: cos + w_g * p_same_gender - w_a * |age gap| on no_gender lists only (0.06 / 0.01); cosine only on gender
  lists. One model for all four lists, nothing depends on the list language, no score normalisation.
- Numbers we can publish:
  - Official evaluation (CodaBench, user-reported 2026-11-18): 10.20 / 11.47 / 14.90 / 18.72, mean 13.82.
    FOP baseline eval: 29.10 / 32.90 / 39.40 / 39.90, mean 35.32.
  - Validation (502 held-out training identities, 240 synthetic lists): 11.12 +- 0.17 (3 seeds); per source and
    heard/unheard in `results/validation_report.csv`; sensitivity and ablations in `results/config_validation*.csv`.

## 2. What the references tell us about the paper

- FAME 2026 papers (1st Simic et al. 23.99; 2nd Farhadipour et al. 24.73; RFOP 33.1; XM-ALIGN; organisers' summary)
  are 2 pages + refs: abstract, short intro, data, method, results with 1-2 tables, one figure, short conclusion.
  They are written as papers (a claim and evidence), not as reproduction manuals.
- Closest prior work: Simic et al. (FAME 2026 winner) also use frozen face/voice encoders plus age-gender features,
  a linear mapping and heavy input dropout (0.9). Farhadipour et al. show that external non-target-language
  VoxBlink data generalises across languages. FAME 2024 winners: keynote-speaker diarization (Tao et al.),
  chaining-cluster post-processing (Chen et al.; transductive, not allowed in FLAG), age/gender score polarisation
  (Tang et al.). FOP is the baseline. The FLAG eval plan frames the question: do models rely on language or gender
  cues instead of identity?
- So our paper should answer the FLAG question with evidence, not list files and scripts.

## 3. Proposed story

Working title: "Frozen Foundation Encoders and Linear Towers for Face-Voice Association across Languages and Gender"
(alternative: "What carries face-voice identity beyond gender and age?").

Claim: a simple system (frozen encoders + two linear towers + contrastive loss with same-gender negatives) cuts the
FLAG baseline from 35.32 to 13.82 mean EER, and controlled experiments on held-out training identities show where
the gain comes from and where it stops.

Contributions (each must have a table row behind it):
1. The system and its official result (13.82 vs 35.32), trained in minutes on one GPU.
2. Which frozen encoders carry cross-modal identity: face recognition vs face-language (FaRL) vs image-text models;
   speaker encoders vs paralinguistic wav2vec2 layers. (new experiment E1)
3. The demographic shortcut: how far gender and age alone go on unconstrained and gender-constrained lists, and what
   the same-gender negatives and hard batches add. (new experiment E2 + existing ablations)
4. The language shift: heard vs unheard on validation and on the official lists; the effect of the South Asian
   (non-Bengali) training groups. (existing results)

## 4. Section plan and page budget (two-column, 2 pages)

| Section | Content | Budget |
|---|---|---|
| Abstract | problem, method in one sentence, 13.82 vs 35.32, main finding | 120 words |
| 1 Introduction | FLAG task and the two shortcuts; related work (FOP, FAME 2024/2026 systems); contributions | 0.45 col |
| 2 Method | encoders (compact, no full table), towers, loss with same-gender negatives, batches, scoring rule; Fig. 1 (single column) | 0.7 col |
| 3 Experimental setup | training data (one small table or a sentence), Bengali filtering, validation protocol, compliance in 2 sentences | 0.4 col |
| 4 Results | Table A: official eval vs FOP per cell. Table B: validation analysis (encoder families, attribute-only, components, heard/unheard). Short discussion | 1.0 col |
| 5 Conclusion | findings, limitations (gender track on Bengali, binary gender cue, YouTube availability), ethics | 0.3 col |
| References | ~20 entries | 1 page |

Dropped from the system description: file paths, scripts, reproduction steps, bundle sizes, the full 16-row encoder
table (one sentence plus citations instead), RNG notes.

## 5. Experiments still needed (validation split only; final_sub code; needs GPU time, user go)

- E1 encoder families (3 seeds each, ~5 min per run): face = recognition only / image-text only / without FaRL /
  without image-text; voice = speaker only / wav2vec2 only. About 8 variants x 3 seeds, ~2 h.
- E2 attribute-only scorer (p_same_gender and age gap, no towers) on the 240 validation lists. CPU, minutes.
- E3 (optional) cosine only vs cosine + cues per track; already partly in `config_validation.csv`.
No dev or eval estimator numbers go into the paper.

## 6. Open decisions for the user

1. Story and title above: OK?
2. Model-selection wording. `tailor_v15/NOTES.md` (11-18) records that training length (1,000 steps), batch 512,
   the VoxBlink2 share and the final recipe were picked with the eval-list estimate, and that validation prefers
   other values for those three. The current system description says all settings were chosen on validation only.
   The paper should not repeat that sentence. Options: (a) one honest sentence (the FAQ allows internal use of
   the evaluation inputs; the delivered system is fixed and compliant), or (b) call them fixed settings and report
   the validation sensitivity in full, including the rows where validation prefers another value. Recommendation: (a).
3. Official rank and whether other teams' results are public (for the abstract/intro).
4. Authors and affiliations: same as the system description?
5. GPU time for E1 (about 2 h): when?

## 7. Decisions (USER 2026-11-29) and draft status

- Story and title: OK. Authors: as in the system description (KUET).
- Ranking (official): TailorTorch 13.82, then 14.42, 15.69, 16.25, 17.62. The paper names only our rank and the
  second-ranked mean (14.42).
- The paper presents the submitted system as a standalone, final system. No mention of how settings were found, no
  "fixed settings" wording, no evaluation-set or estimator use. Show only validation rows that support the system
  (no VoxBlink2-share row, no training-length or batch-size rows). No new experiments, not even as validation rows:
  the system is final. Every number shown is a true result; no sentence claims that all settings were chosen on
  validation or that no variant beats the system.
- No training, testing or validation runs until the user says so (PC busy). E1/E2 above are dropped.
- Draft 1: `main.tex`, `refs.bib`, template `spconf.sty`/`IEEEbib.bst` (ICASSP 2027 paper kit,
  cmsworkshops.com/ICASSP2027/papers/PaperFormat/, copies in `kit/`). Build: `~/.local/bin/tectonic main.tex`
  (the `[T1]{fontenc}` line makes Times work under XeTeX). Length: ~3 pages of content + ~1.6 pages of
  references; must shrink to 2 + 1.
- 2026-11-29 (USER: better figure, 3-page version, drop the full validation table): `main.tex` is now the 3-page
  version (2 pages content + references on page 3, bibliography in \footnotesize, long author lists cut to 3 + et al.).
  Removed: validation-by-condition table, training-data table (now one sentence), batch shares, MAV-Celeb v2 and
  learning-rate rows. Figure redrawn in `fig_system.tex` (shared by both versions). The long first draft is
  `draft_long.tex`. None of the FAME 2026 papers shows a per-condition validation breakdown: they have one official
  table plus at most one dev or ablation table.
- 2026-11-29 later (USER: emails, 4-page working version, cut system-description talk, hand-made-looking figure):
  `main.tex` = working version (3 pages content + refs; cut to 2 + 1 at the very end). `main_3page.tex` = the earlier
  2 + 1 cut (uses `fig_system_v1.tex`). New full-width figure `fig_system.tex` (figure*, drawn icons, encoder stacks,
  feature bars, shared-space sketch, snowflake = frozen). Text reframed as a paper: shortcut motivation, bilinear view
  of the towers, why L_same, discussion of the official results (relative gains by track), "where errors remain".
  Removed implementation inventory (model sizes, layer numbers, 1/sqrt(k), counts of clips, c0/c1, schedule details,
  compliance sentences in the method).
- 2026-11-29 (USER: no code link, bigger figure text, less validation): GitHub link removed (main, main_3page). Figure
  text now footnotesize/scriptsize with fewer words (model names only in the text). Validation reduced to one
  setup sentence and the four removal rows (sensitivity rows and the per-group "where errors remain" paragraph cut).
- 2026-11-29 (USER: drop Table 2, effects of 0.1-0.4 are too small to show; only multi-point effects deserve a
  table): ablation table, its paragraph and the validation setup removed from `main.tex`. Design choices keep their
  reasons in the text, plus one qualitative line each for hard batches and South Asian groups ("removing them raised
  the gender-constrained EER on held-out identities for every seed", checked per seed in config_validation_runs.csv).
  The version with the table is kept as `main_with_ablation.tex` (rebuilt from the removed pieces).
- 2026-11-29 (USER: re-add missing information): encoder table (model, dim, training data, attributes), preprocessing
  (FaceNet loose crop 160, image-text 224, ArcFace SCRFD 112 + flip, Silero VAD, 3 s windows / 1.5 s hop over 6 s,
  wav2vec2 time average), 1/sqrt(k) concat and 4,864/5,056-d inputs, 2.5 M trainable parameters, batch details
  (512 ids, 35% hard batches, 63 nearest, 8 samples), training paragraph (AdamW, wd 1e-4, warm-up 200, peak 1e-3,
  1,000 updates, ~15 min on a 12 GB GPU), training-data table + 1,321 Bengali clips, FLAG gender labels, evaluation
  paragraph (2,326 trials, 4 lists, mean EER). Note: FaceNet takes the loose image (code), not an aligned face as
  final_sub/README.md says.
- 2026-11-29 (USER: keep this version as backup, then make a 3-page version): backup = `main_4page.tex/.pdf`
  (figure frozen as `fig_system_4page.tex`). `main.tex` is now 2 pages of content + references alone on page 3:
  encoder table compact (\scriptsize, citations inside), data table replaced by totals (15,433 ids, 700k faces, 610k
  voices, 79% non-English), no SCRFD/Silero/AdamW citations, FOP numbers only in the table, conclusion as a run-in
  paragraph, figure 0.3 cm shorter (dimension labels above the bars).
- 2026-11-29 (USER: drop rule-compliance statements): removed from main.tex and main_4page.tex: "no identity was
  linked to external sources", "Each trial is scored on its own", "All encoders are public and frozen, and no Bengali
  speech is used in training", "without Bengali speech" in the abstract, "labels only"; contribution (iii) reframed as
  speakers of related South Asian languages. Kept: Bengali removal once in Training data (experimental design) and
  the binary-gender limitation (FLAG asks for limitations and biases).
- 2026-11-29 (USER: proper research on citations): audit in CITATIONS.md; venues verified; 7 entries corrected (ICASSP 2026 x4, ACM MM 2024, NeurIPS 2025 x2); removed nagrani2018pins, hannan2025paeff; 30 references remain.
- 2026-11-29 (USER): only two versions kept: draft_long.tex (= the former 4-page version, fig_system_long.tex) and main.tex (3-page, fig_system.tex); 4-page, ablation and old 3-page versions removed (still in commit cef52af).

## 2026-11-30: merged from the teammate draft (flag-competition-draft-paper.pdf)
- New system figure (fig_system.tex, used by main.tex and draft_long.tex; fig_system_long.tex removed): encoder chips
  with dims, bars proportional to dimension, training view (all / same-gender similarity matrices), inference view.
  Redrawn in TikZ (the teammate's source is not in the repo).
- Data table (counts only; share column and South Asian rows dropped by USER 2026-11-30; shares were 13/27/3/27/7/17/7, South Asian groups
  drawn apart from their source, verified in fvmatch/train.py). main.tex: encoder table folded into the text to keep 2+1.
- Fixes: L2 after block centring; cosine schedule (4,000-step horizon, stopped at 1,000); contribution (ii) and
  conclusion lead with hard same-gender batches (same-gender term alone: +0.01); gap between tracks = relative, in
  points it shrinks (8.7 -> 6.0).
- Not taken (USER): encoder study (later separate publication), setting-change plot, code link.
- 2026-11-30 (USER: "we must add validation things"): Validation paragraph in both papers: 502 held-out training ids,
  240 lists (20 x 200 trials x 6 source/language conditions x 2 tracks, no Bengali), system 11.12% (seeds 0-2, std 0.17).
  Source: final_sub/README.md + results/config_validation.csv. No sweep/ablation numbers.
- 2026-11-30 design reasons (USER "go"): schedule described as near-constant LR (cosine horizon 4,000, 1e-3 -> 0.9e-3 at
  update 1,000; no claim about why 1,000: validation favours longer training, eval-based reason not stated); honest
  structural reasons for 1/sqrt(k) (unit length, equal weight), 63 x 8 = 512 batch slots, dropout 0.7 (~5,000 inputs).
  No reasons given for tau, 256-d, 35%, cue weights.
