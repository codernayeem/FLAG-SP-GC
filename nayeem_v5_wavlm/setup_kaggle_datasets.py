import os
import json
import shutil
from pathlib import Path

base_dir = Path("f:/FLAG-SP-GC/kaggle_splits")

# Setup Dataset Part 1
d1 = base_dir / "dataset_part1"
d1.mkdir(parents=True, exist_ok=True)
meta1 = {
    "title": "FLAG 2027 Train Voices Part 1",
    "id": "nayeem898/flag-train-voices-part1",
    "licenses": [{"name": "CC0-1.0"}]
}
with open(d1 / "dataset-metadata.json", "w") as f:
    json.dump(meta1, f, indent=2)

zip1 = base_dir / "flag_train_voices_part1.zip"
target_zip1 = d1 / "flag_train_voices_part1.zip"
if not target_zip1.exists():
    shutil.move(str(zip1), str(target_zip1))
print(f"Dataset Part 1 ready at {d1}: {list(d1.glob('*'))}")

# Setup Dataset Part 2
d2 = base_dir / "dataset_part2"
d2.mkdir(parents=True, exist_ok=True)
meta2 = {
    "title": "FLAG 2027 Train Voices Part 2",
    "id": "nayeem898/flag-train-voices-part2",
    "licenses": [{"name": "CC0-1.0"}]
}
with open(d2 / "dataset-metadata.json", "w") as f:
    json.dump(meta2, f, indent=2)

zip2 = base_dir / "flag_train_voices_part2.zip"
target_zip2 = d2 / "flag_train_voices_part2.zip"
if not target_zip2.exists():
    shutil.move(str(zip2), str(target_zip2))
print(f"Dataset Part 2 ready at {d2}: {list(d2.glob('*'))}")
