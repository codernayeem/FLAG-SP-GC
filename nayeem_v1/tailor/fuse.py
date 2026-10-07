"""Fusion of cached head scores (no dev statistics: weights and scales come from training-side data only).

mode "head":   plain mean over all heads (current default, s06/s08).
mode "family": mean of family means, so large families do not dominate.
mode "hoz":    each head z-scored with mean/std of its own held-out vox1test scores (heads without held-out
               scores keep a fixed unit scale), then family means.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402
import run  # noqa: E402

LISTS = [n for n, _, _ in lib.LISTS]


def head_scale(tag):
    z = run.load_scores(tag)
    if "_ho_score" in z:
        h = z["_ho_score"]
        return float(h.mean()), float(h.std() + 1e-6)
    return 0.0, 1.0


def fuse(families: list[list[str]], mode: str = "head") -> dict:
    out = {}
    for n in LISTS:
        if mode == "head":
            out[n] = np.mean([run.load_scores(t)[n] for f in families for t in f], 0)
            continue
        fam_means = []
        for f in families:
            xs = []
            for t in f:
                s = run.load_scores(t)[n]
                if mode == "hoz":
                    mu, sd = head_scale(t)
                    s = (s - mu) / sd
                xs.append(s)
            fam_means.append(np.mean(xs, 0))
        out[n] = np.mean(fam_means, 0)
    return out
