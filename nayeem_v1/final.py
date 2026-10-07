"""Compose a submission: mean of cached head scores per track + fixed-weight cues; write zip; run estimator.

python final.py <name> --ng tagA,tagB --g tagC,tagD [--age W] [--gender_ng W]
No per-list statistics are used: every dev pair is scored from its own face and voice only.
"""
import argparse
import subprocess
import sys

import numpy as np

import cues
import lib
import run

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--ng", required=True)
ap.add_argument("--g", required=True)
ap.add_argument("--age", type=float, default=0.0)
ap.add_argument("--gender_ng", type=float, default=0.0)
a = ap.parse_args()

am = cues.age_match() if a.age else None
ga = cues.gender_agree() if a.gender_ng else None
out = {}
for name, _, _ in lib.LISTS:
    tags = (a.ng if name.startswith("no_gender") else a.g).split(",")
    s = np.mean([run.load_scores(t)[name] for t in tags], 0)
    if am is not None:
        s = s + a.age * am[name]
    if ga is not None and name.startswith("no_gender"):
        s = s + a.gender_ng * ga[name]
    out[name] = s
lib.score_gt(out, tag=a.name)
z = lib.write_zip(out, run.OUT / "subs" / f"{a.name}.zip")
print("zip:", z)
subprocess.run([sys.executable, str(lib.REPO / "ground_truth_estimator" / "evaluate_submission.py"), str(z),
                "--polarity", "distance"])
