import os
import sys
import zipfile
import shutil
from pathlib import Path
import numpy as np
import pandas as pd


def prepare_audio_splits(seed=42):
    train_txt = Path("f:/FLAG-SP-GC/dataset/train_set/train_set/train_English.txt")
    root_dir = train_txt.parent  # f:/FLAG-SP-GC/dataset/train_set/train_set

    with open(train_txt, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    n_total = len(lines)
    print(f"Total pairs in train_English.txt: {n_total}")

    np.random.seed(seed)
    perm = np.random.permutation(n_total)
    half = n_total // 2

    part1_idx = sorted(perm[:half])
    part2_idx = sorted(perm[half:])

    splits = [
        ("part1", part1_idx),
        ("part2", part2_idx),
    ]

    base_out = Path("f:/FLAG-SP-GC/kaggle_splits")
    base_out.mkdir(parents=True, exist_ok=True)

    for name, indices in splits:
        print(f"\nProcessing {name} ({len(indices)} pairs)...")
        part_dir = base_out / name
        part_dir.mkdir(parents=True, exist_ok=True)

        manifest_rows = []
        for idx in indices:
            line = lines[idx]
            parts = line.split()
            # pair_id, is_pos, voice_rel, face_rel, speaker_id, class_idx
            manifest_rows.append({
                "original_index": idx,
                "pair_id": parts[0],
                "label": int(parts[1]),
                "voice_path": parts[2],
                "face_path": parts[3],
                "speaker_id": parts[4],
                "class_idx": int(parts[5]),
            })

        df_manifest = pd.DataFrame(manifest_rows)
        manifest_path = part_dir / f"manifest_{name}.csv"
        df_manifest.to_csv(manifest_path, index=False)
        print(f"  + Saved manifest: {manifest_path} ({len(df_manifest)} rows)")

        # Unique voices needed
        unique_voices = sorted(df_manifest["voice_path"].unique())
        print(f"  + Unique voice files to package: {len(unique_voices)}")

        # Create zip archive of the voice files
        zip_out = base_out / f"flag_train_voices_{name}.zip"
        print(f"  + Packaging {zip_out.name}...")
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            # Include manifest
            zf.write(manifest_path, arcname=f"manifest_{name}.csv")
            for v_rel in unique_voices:
                src_path = root_dir / v_rel
                if src_path.exists():
                    zf.write(src_path, arcname=v_rel)
                else:
                    print(f"    WARNING: Missing {src_path}")

        print(f"  + Done {name}! Archive size: {zip_out.stat().st_size / (1024*1024):.2f} MB")

    print("\nAll splits successfully prepared and zipped!")


if __name__ == "__main__":
    prepare_audio_splits(seed=42)
