#!/usr/bin/env bash
# Step 0 (optional convenience): Download pre-extracted features from Google Drive for fast
# reproduction of model selection (Step 3) and training (Step 4) without re-extracting from raw media.
#
# Usage:
#   export FVM_DATA=/path/to/data
#   bash scripts/00_download_preextracted_embeddings.sh [GDRIVE_FILE_ID]

set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"

GDRIVE_ID="${1:-YOUR_GDRIVE_FILE_ID_HERE}"

if [ "$GDRIVE_ID" = "YOUR_GDRIVE_FILE_ID_HERE" ]; then
  echo "Error: Please provide your Google Drive file ID as an argument or edit this script."
  echo "Usage: bash scripts/00_download_preextracted_embeddings.sh <GDRIVE_FILE_ID>"
  exit 1
fi

mkdir -p "$FVM_DATA"
ARCHIVE="$FVM_DATA/flag27_features_bundle.tar.gz"

echo "Downloading pre-extracted features bundle (~12 GB)..."
gdown "$GDRIVE_ID" -O "$ARCHIVE"

echo "Unpacking into $FVM_DATA..."
tar -xzf "$ARCHIVE" -C "$FVM_DATA"
rm -f "$ARCHIVE"

echo "Done! Features unpacked successfully to $FVM_DATA/features/ and $FVM_DATA/raw/challenge/"
