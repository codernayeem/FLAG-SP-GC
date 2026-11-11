#!/usr/bin/env python3
"""EVAL-set estimator (tailor_v13, analysis only, never selects an upload): EER of a submission (.zip or folder) against labels.csv in this folder.

Estimator, not CodaBench. Labels: ground_eval rule t60_65 (see README.md); EER as the official scorer computes it.

python ground_truth_v0/new/evaluate_submission.py <zip|dir> [--polarity distance|similarity] [--labels labels.csv]
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
CELLS = [("no_gender", "English", "heard"), ("no_gender", "Bangla", "unheard"),
         ("gender", "English", "heard"), ("gender", "Bangla", "unheard")]


def eer(y: np.ndarray, sim: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def read(sub: Path, track: str, lang: str, cond: str) -> pd.Series:
    name = f"{track}/sub_score_v4_{lang}_{cond}.txt"
    if sub.is_dir():
        raw = (sub / name).read_bytes()
    else:
        with zipfile.ZipFile(sub) as zf:
            hit = [n for n in zf.namelist() if n == name or n.endswith("/" + name)]
            if len(hit) != 1:
                raise SystemExit(f"{sub}: expected one {name}, found {hit}")
            raw = zf.read(hit[0])
    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, names=["pair_id", "score"], dtype={0: str})
    return df.set_index("pair_id").score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--polarity", choices=["distance", "similarity"], default="distance",
                    help="distance = lower means same person (the CodaBench format)")
    ap.add_argument("--labels", default=str(HERE / "labels.csv"))
    a = ap.parse_args()
    lab = pd.read_csv(a.labels, dtype={"pair_id": str})
    sign = -1.0 if a.polarity == "distance" else 1.0
    sub = Path(a.submission)
    print("=" * 74)
    print(f"Submission: {sub.name}   polarity: {a.polarity}   labels: ground_eval (eval set, analysis only)")
    print("=" * 74)
    print(f"{'track':11s} {'test':9s} {'cond':10s} {'pairs':>6s} {'pos':>6s} {'EER':>10s}")
    print("-" * 74)
    out = []
    for track, lang, cond in CELLS:
        lt = lab[(lab.track == track) & (lab.lang == lang)].set_index("pair_id")
        s = read(sub, track, lang, cond)
        missing = lt.index.difference(s.index)
        if len(missing):
            raise SystemExit(f"{track}/{lang}: {len(missing)} pair_ids missing from the submission")
        e = 100 * eer(lt.label.to_numpy(), sign * s.reindex(lt.index).to_numpy(np.float64))
        out.append(e)
        print(f"{track:11s} {lang:9s} {cond:10s} {len(lt):6d} {int(lt.label.sum()):6d} {e:9.2f}%")
    print("-" * 74)
    print(f"OVERALL: mean EER over 4 cells = {np.mean(out) / 100:.4f} ({np.mean(out):.2f}%)   [estimator, not CodaBench]")
    print("=" * 74)


if __name__ == "__main__":
    main()
