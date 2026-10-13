"""Score pulled tailor npz files on the local GT estimator labels and log them to ../out/results.csv.

python evalpull.py <pulled_out_dir>
Copies every <tag>.npz to ../out/scores/ so final.py can compose them.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402
import run  # noqa: E402

src = Path(sys.argv[1])
mets = {}
if (src / "metrics.jsonl").exists():
    for line in open(src / "metrics.jsonl"):
        m = json.loads(line)
        mets[m["tag"]] = m
rows = []
for p in sorted(src.glob("*.npz")):
    shutil.copy(p, run.SC / p.name)
    sc = run.load_scores(p.stem)
    res = lib.score_gt(sc, verbose=False)
    m = mets.get(p.stem, {})
    run.log(p.stem, {**m.get("cfg", {}), "vox1test_eer": m.get("vox1test_eer")}, res, m.get("secs", 0))
    rows.append((res["overall"], p.stem, res, m.get("vox1test_eer")))
for o, tag, r, v in sorted(rows):
    print(f"{tag:<22s} " + "  ".join(f"{k} {r[k]:5.2f}" for k in ["NG-En", "NG-Bn", "G-En", "G-Bn", "overall"])
          + f"   vox1t {v}")
