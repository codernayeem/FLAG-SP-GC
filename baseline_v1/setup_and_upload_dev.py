import json
import shutil
from pathlib import Path

base_dir = Path("f:/FLAG-SP-GC/kaggle_dev_splits")

# 1. Dev English Dataset
d_en = base_dir / "dataset_dev_english"
d_en.mkdir(parents=True, exist_ok=True)
meta_en = {
    "title": "FLAG 2027 Dev Voices English",
    "id": "nayeem898/flag-dev-voices-english",
    "licenses": [{"name": "CC0-1.0"}]
}
with open(d_en / "dataset-metadata.json", "w") as f:
    json.dump(meta_en, f, indent=2)

zip_en = base_dir / "flag_dev_voices_english.zip"
tgt_en = d_en / "flag_dev_voices_english.zip"
if zip_en.exists() and not tgt_en.exists():
    shutil.move(str(zip_en), str(tgt_en))

# 2. Dev Bangla Dataset
d_bn = base_dir / "dataset_dev_bangla"
d_bn.mkdir(parents=True, exist_ok=True)
meta_bn = {
    "title": "FLAG 2027 Dev Voices Bangla",
    "id": "nayeem898/flag-dev-voices-bangla",
    "licenses": [{"name": "CC0-1.0"}]
}
with open(d_bn / "dataset-metadata.json", "w") as f:
    json.dump(meta_bn, f, indent=2)

zip_bn = base_dir / "flag_dev_voices_bangla.zip"
tgt_bn = d_bn / "flag_dev_voices_bangla.zip"
if zip_bn.exists() and not tgt_bn.exists():
    shutil.move(str(zip_bn), str(tgt_bn))

print("Dev dataset folders ready for Kaggle upload:")
print(f"  English: {list(d_en.glob('*'))}")
print(f"  Bangla: {list(d_bn.glob('*'))}")
