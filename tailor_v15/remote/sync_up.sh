#!/usr/bin/env bash
# 11-17: push the training worker's inputs to kminds-pc-1 (ML27, ~/.ssh/config), remote root ~/.cache/.k27.
# WHITELIST only: training code (src, tailor_v0/1/2/15), run configs (config.yaml only), id sets, the FLAG gender CSV,
# list/metadata files of the challenge data (no media), and the features of the 14 encoders + 3 attribute models the
# v15 recipes read. Never: estimator labels (ground_truth_*), systems, subs, raw media, notes of other folders.
# usage: bash tailor_v15/remote/sync_up.sh [code]   ("code" = code + configs only, fast)
set -e
cd "$(dirname "$0")/../.."
H=kminds-pc-1
R=.cache/.k27
E="facenet arcface_r100 farl_b16 clip_vith14 pe_core_l14 metaclip2_g14 wespeaker_r293 ecapa_sb wespeaker_r34 aud24_l12 vb2_samr100ft aud24_l6 aud24_l18 audemo_l6 mivolo_v2 audeering_age_gender insightface_genderage"
ssh $H "mkdir -p $R/tailor_data/raw/challenge $R/tailor_data/features"
T=$(mktemp)
{ git ls-files src tailor_v0 tailor_v1 tailor_v2 tailor_v15 pyproject.toml; git ls-files --others --exclude-standard tailor_v15 | grep -E "\.(sh|py)$"; } | grep -v -i "ground_truth" > $T
ls -d tailor_v7/x8/v15/runs/*/config.yaml tailor_v7/runs/*/config.yaml 2>/dev/null >> $T || true
find tailor_data/work/idsets -type f >> $T
echo tailor_data/work/list_sources.json >> $T
echo dataset/meta_file_train_set.csv >> $T
find tailor_v1/cache -maxdepth 1 -type f -size -200M >> $T
rsync -a --files-from=$T ./ $H:$R/
rsync -a --include='*/' --include='*.txt' --include='*.csv' --include='*.parquet' --include='*.json' --exclude='*' \
  tailor_data/raw/challenge/ $H:$R/tailor_data/raw/challenge/
# list registry holds absolute paths: point them at the worker root
ssh $H "sed -i 's|/home/vscode/FLAG-SP-GC/|/home/vscode/.cache/.k27/|g' $R/tailor_data/work/list_sources.json"
echo "code synced ($(wc -l < $T) files)"
[ "$1" = code ] && exit 0
cd tailor_data/features
: > $T
for s in */; do s=${s%/}
  ls $s/*.parquet $s/*.json 2>/dev/null >> $T || true
  for e in $E; do [ -d $s/$e ] && find -L $s/$e -type f ! -name "windows.*" >> $T; done
done
echo "features: $(wc -l < $T) files"
rsync -a -L --partial --info=progress2 --files-from=$T ./ $H:$R/tailor_data/features/
echo "sync done"
