"""ground-v0 stays isolated (no main-path package imports it) and its stored estimator is consistent."""

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MAIN = ["src/flag", "tailor_v0/tailor", "tailor_v1/tv1", "tailor_v2/tv2"]
NEW = REPO / "ground_truth_v0" / "new"


def test_main_path_never_imports_ground_v0():
    hits = [str(p.relative_to(REPO)) for d in MAIN for p in (REPO / d).rglob("*.py") if "ground_v0" in p.read_text()]
    assert hits == []


def test_stored_labels_match_meta_and_cover_dev():
    meta = json.loads((NEW / "meta.json").read_text())
    assert hashlib.sha256((NEW / "labels.csv").read_bytes()).hexdigest() == meta["labels_sha256"]
    lab = pd.read_csv(NEW / "labels.csv", dtype={"pair_id": str})
    assert len(lab) == 4864 and not lab.duplicated(["pair_id", "track"]).any()
    assert set(lab.label) == {0, 1}


def test_evaluator_scores_its_own_labels_zero(tmp_path):
    lab = pd.read_csv(NEW / "labels.csv", dtype={"pair_id": str})
    z = tmp_path / "self.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for (track, lang), g in lab.groupby(["track", "lang"]):
            cond = "heard" if lang == "English" else "unheard"
            buf = io.StringIO()
            for pid, y in zip(g.pair_id, g.label):
                buf.write(f"{pid} {-float(y)}\n")  # distance: lower = same
            zf.writestr(f"{track}/sub_score_v4_{lang}_{cond}.txt", buf.getvalue())
    out = subprocess.run([sys.executable, str(NEW / "evaluate_submission.py"), str(z)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "(0.00%)" in out.stdout
