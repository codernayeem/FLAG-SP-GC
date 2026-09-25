# FLAG 2027: face-voice association

Code for the FLAG 2027 challenge (ICASSP 2027 Grand Challenge). Rules and working conventions are in `CLAUDE.md`, background in `RESEARCH_BRIEF.md`, and pretrained models and data used are listed in `docs/declarations.md`.

## Setup

```bash
pip install -e .[dev]
export FLAG_DATA=/path/to/Dataset   # default: ./Dataset (the extracted challenge archives)
```

The gender metadata CSV is looked up in `$FLAG_GENDER_META`, then `$FLAG_DATA/meta_file_train_set.csv`, then next to `$FLAG_DATA`.

## Commands

Every `make` target also runs as `python -m flag.tasks <target>`.

| Command | What it does |
|---|---|
| `make index` | Builds `data/index.parquet` (one row per list and pair, sha1 per file). |
| `make report` | Prints the sanity report: pair counts, reuse, shared files, durations. |
| `make provided` | Loads the organiser features and checks row alignment. |
| `make baseline` | Trains FOP and writes the day-1 direction-check zips to `subs/`. |
| `make test` | Runs pytest. |
| `python -m flag.ledger add/result/report` | Submission ledger with a budget guard. |

## Score convention

Scores are similarities (higher = same person) everywhere in the code. `flag.config.SCORE_SIGN` is applied once, in `flag.submit.write_zip`.
