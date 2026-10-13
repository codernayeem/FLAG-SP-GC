> **Imported 2026-10-07 as `nayeem_v1/`** (from `nayeem_sub20_transfer_2026-10-08.zip`, folder `nayeem_sub20/`; paths in
> these docs still say `nayeem_sub20`). Kept as an experiment direction and reference; `claude_memory/` and `TRANSFER.md`
> were not imported (their CodaBench table is in `tailor_v2/STUDY_nayeem_v1.md`). On this repo:
> - Do NOT run `final.py`, `run.py --eval`, `tailor/evalpull.py` or anything calling `lib.score_gt`: it reads the
>   estimator's label file, which CLAUDE.md forbids. Score zips only with `ground_truth_estimator/evaluate_submission.py`.
> - No Kaggle: this PC has an RTX 4070; training runs locally (`tailor_v2/`). The Kaggle packs are not needed.
> - Heads saved dev scores only (no weights): none of these heads can score the eval lists without retraining.

# nayeem_sub20: inductive face-voice heads for FLAG 2027

Goal: overall EER under 20 on the GT estimator, with no test-time adaptation (every dev/eval pair is scored
from its own face and voice with fixed weights; no per-list statistics, no clustering of test data).

Best result so far: **s08_all_reruns = 22.47 on CodaBench dev** (estimator 25.59). History in
[NOTES.md](NOTES.md), impact of every dataset/encoder in [IMPACT.md](IMPACT.md).

## How it works

1. Pretrained face and voice embeddings (no encoder is trained here):
   - master features (`nym_data/master_embeddings_kaggle`, Kaggle `flag-2027-master-embeddings`) for the b1 heads;
   - `flag27_embeddings_tailor_v0` (local, 14 GB) repacked by sha1 for Kaggle: VoxCeleb2-dev (~6k identities),
     MAV-Celeb v1/v3, VoxCeleb2 test, VoxBlink2, plus attributes (age, gender) and 3 s voice windows.
2. Cross-modal heads (MLP per modality, supervised cross-modal contrastive loss) trained on Kaggle GPU/CPU.
3. Per-track ensembles: no-gender lists and gender lists each average a broad set of head families
   (`tailor/fam.py`); no-gender lists add a fixed gender-agreement cue (+0.03).
4. `final.py` writes the CodaBench zip (scores negated: lower = same) and runs the GT estimator.

GT labels (`ground_truth_estimator/`) are used only locally, as pair_id -> label for evaluation. They never
feed training and never go to Kaggle (kernels return dev score files only).

## Submissions (`out/subs/`)

| zip | what | estimator | CodaBench dev |
|---|---|---:|---:|
| s01_avg6_gNG | mean of 6 master-feature heads + gender cue | 28.89 | - |
| s02_avg10_gNG | mean of 10 master-feature heads + gender cue | 27.61 | 26.27 |
| s03_b8t9_gNG | 8 b1 heads + 9 VoxCeleb2-dev (tailor) heads | 26.60 | - |
| s04_track | per-track families (NG: b1+tailor+attr, G: b1+within-gender) | 25.70 | 23.77 |
| s05_track_all | s04 + all t7/t8 heads | 25.87 | 23.17 |
| s06_all | all families (NG 58, G 48 heads) | 25.70 | 22.52 |
| s07_hb | b1 + hard-batch families only | 25.70 | 22.88 |
| **s08_all_reruns** | s06 + new-seed re-runs (NG 64, G 52) | 25.59 | **22.47** |
| s09_broadest | s08 + t17/t18 heads (NG 75, G 54) | 25.68 | not uploaded |

`subs/submission_s03_multilingual_ensemble.zip` is an older zip from 2026-10-06 (not from this pipeline).

## Layout

| Path | What |
|---|---|
| `lib.py` | loaders for master features, EER, GT scorer, zip writer (SCORE_SIGN = -1) |
| `heads.py`, `run.py` | b1-family heads on master features (CPU); `run.py --eval <dir>` scores pulled npz |
| `cues.py`, `gender.py` | gender-agreement and age cues (trained on train rows only) |
| `final.py` | compose per-track ensemble + cue, write zip, run estimator |
| `kaggle/heads/push.py` | push a b1-family batch (`cfg_b*.py`) as a Kaggle CPU kernel |
| `kaggle/wait_pull.sh` | wait for a kernel, pull its output |
| `tailor/pack.py`, `zippack.py` | build `nsub20-tailor-pack` (sha1-keyed embeddings, pair tables, dev lists) |
| `tailor/winpack.py`, `extrapack.py` | build `nsub20-tailor-win` (voice windows) and `nsub20-tailor-extra` (adaface, r50, LID) |
| `tailor/th.py` | GPU trainer and scorer (all options documented in `Cfg`) |
| `tailor/kpush.py` | push a tailor batch (`cfg_t*.py`) to Kaggle GPU; waits until the code version is live |
| `tailor/evalpull.py` | score pulled npz on the GT estimator, log to `out/results.csv`, copy to `out/scores/` |
| `tailor/fam.py`, `fuse.py` | head families and fusion modes |
| `tailor/audit.py`, `impact.py` | leakage audit (report only); impact table from `out/results.csv` |
| `out/results.csv` | every head ever scored (tag, 4 cells, overall, config) |
| `prior_kernels/` | earlier extraction / experiment kernels, kept for reference |
| `handcrafted.py`, `cca.py` | tried, not useful |

Not in git (see `.gitignore`): packs and zips (~15 GB), Kaggle pulls, cached scores, submission zips.

## Run a batch

```bash
cd nayeem_sub20/tailor
python kpush.py t19 cfg_t19.py            # GPU kernel nsub20-tailor-t19 (add --cpu, --audit if needed)
sh ../kaggle/wait_pull.sh nsub20-tailor-t19 pulled_t19
python evalpull.py pulled_t19/out         # per-head GT estimator table
# add the new tags to fam.py, then from nayeem_sub20/:
python final.py s10_name --ng <tags> --g <tags> --gender_ng 0.03
```

Kaggle datasets (all private): `nsub20-tailor-pack`, `nsub20-tailor-win`, `nsub20-tailor-extra`,
`nsub20-tailor-code`, `nsub20-code`, `flag-2027-master-embeddings`.

## Rules followed

- No local training (laptop limits); every head is trained in a Kaggle kernel.
- No encoder trained on Bengali speech (the CommonLanguage LID model has 45 languages, none Bengali).
- External data: VoxCeleb2 (dev, test), VoxCeleb1 test (held out, for a sanity metric), MAV-Celeb v1/v3,
  VoxBlink2; Bengali-LID clips were dropped when the features were built.
- Estimator runs about 3 points above CodaBench and ranks close systems unreliably (~1 point seed noise per head);
  prefer broad family ensembles over picking single heads.
