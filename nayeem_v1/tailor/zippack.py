"""Bundle the flat pack into one stored zip per source (Kaggle create fails with ~250 file tokens)."""
import zipfile
from collections import defaultdict
from pathlib import Path

src = Path(__file__).with_name("pack")
dst = Path(__file__).with_name("packzip")
dst.mkdir(exist_ok=True)
groups = defaultdict(list)
for p in sorted(src.iterdir()):
    if p.name == "dataset-metadata.json":
        continue
    g = p.name.split("__")[0]
    groups["challenge" if g in ("dev", "train") else g].append(p)
for g, files in groups.items():
    with zipfile.ZipFile(dst / f"{g}.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in files:
            z.write(p, p.name)
    print(g, len(files), round((dst / f"{g}.zip").stat().st_size / 1e9, 2), "GB", flush=True)
(dst / "dataset-metadata.json").write_text((src / "dataset-metadata.json").read_text())
