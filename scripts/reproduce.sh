#!/usr/bin/env bash
# Reproduce our FLAG 2027 submission from the raw challenge data.
#
# Needs: the challenge archives extracted under $FLAG_DATA (see README "Setup"), a Kaggle account
# with the API configured (kaggle.json, never committed), and `pip install -e .[dev]`.
# Heavy feature extraction runs on Kaggle GPUs; everything else runs on CPU.
#
# Stages that do not have a CLI yet are TODO comments. Do not invent flags for them.
set -euo pipefail

cd "$(dirname "$0")/.."
export FLAG_DATA="${FLAG_DATA:-$PWD/Dataset}"
CONFIG="${1:-configs/head_provided.yaml}"   # TODO: replace with the frozen final config (P10)

echo "== 1. Index the raw data (data/index.parquet, sha1 per file)"
python -m flag.data.index

echo "== 2. Organiser features into the feature cache (vggface_fc7, ecapa_provided)"
python -m flag.features.provided_cache

echo "== 3. Local validation folds (data/folds.json); also trains the FOP baseline on CPU"
python -m flag.validation

echo "== 4. Upload code and data to PRIVATE Kaggle datasets"
python -m flag.kaggle.sync code
python -m flag.kaggle.sync data

echo "== 5. Feature extraction on Kaggle GPUs"
python -m flag.kaggle.push extract-faces --module flag.jobs.extract_faces
python -m flag.kaggle.push extract-voices --module flag.jobs.extract_voices
python -m flag.kaggle.pull flag27-extract-faces --wait
python -m flag.kaggle.pull flag27-extract-voices --wait
# External identities (only if config.ALLOW_EXTERNAL_DATA is True and declared in docs/declarations.md):
# python -m flag.kaggle.push fetch-mavceleb --module flag.jobs.fetch_mavceleb
# python -m flag.kaggle.pull flag27-fetch-mavceleb --wait
# TODO: extraction over the external index once P05 stage B has a CLI.

echo "== 6. Head training, local CV and dev scoring (runs/<utc>_<hash>/)"
python -m flag.run "$CONFIG"

# == 7. Gender-aware scoring and Tier A normalisation
# TODO: no CLI yet. Tier A stays off unless the organisers allow it (config.TRANSDUCTIVE_TIER_A).

# == 8. Score fusion across runs
# TODO: no CLI yet.

# == 9. Submission zips (subs/*.zip). flag.submit.write_zip applies config.SCORE_SIGN.
# TODO: no CLI yet that turns a run's dev_scores.parquet (or the eval lists) into a zip.
#       Use the frozen manifest from P10 to pin run ids, configs and git sha.

echo "== 10. Paper tables from ledger.csv and runs/"
python -m flag.paper.tables
