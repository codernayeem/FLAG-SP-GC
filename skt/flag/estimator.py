"""Offline dev-EER estimator: rank candidate zips without spending CodaBench submissions.

How it works:
1. Pseudo-labels come from our best verified submission (the "labeller", default p006, dev 27.68):
   in each dev list the top 50% of pairs by its similarity are labelled "match". The true dev
   positive rate is exactly 50% in every list (CodaBench detailed results).
2. Proxy EER is a candidate's EER against those pseudo-labels, per cell.
3. Calibration: per cell, a line real_dev_EER = labeller_real + a * proxy (through the anchor), fitted on submissions
   whose real per-cell dev EERs are known (excluding the labeller). Leave-one-out error is reported.

Ethics and rules:
- No manual labelling.
- No cross-trial face/voice clustering (Tier B): each label comes only from the labeller's own
  per-pair score.
- Used only to choose what to submit, never inside a submitted score.
- The proxy is biased towards systems similar to the labeller. Trust the calibrated number only
  within its leave-one-out error.

    python -m flag.estimator estimate subs/candidate.zip [--labeller subs/p006_...zip]
    python -m flag.estimator calibrate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from flag.config import LIST_KEYS, REPO_ROOT
from flag.data.index import sha1_file
from flag.metrics import eer
from flag.submit import read_similarities

LABELLER = REPO_ROOT / "skt_v3" / "submission" / "submission_v3_team_fusion.zip"  # p006 (tracked)
CELLS = ["ng_en", "ng_bn", "g_en", "g_bn"]  # order of LIST_KEYS
NEAR = 8.0  # proxy EER below this: the candidate is close to the labeller (see estimate)
# Submissions with known real per-cell dev EERs (CodaBench), in LIST_KEYS order.
KNOWN = {
    "skt_p003": ("skt_v2/submission/submission_v2_pertrack_composite.zip", [25.99, 30.58, 32.18, 40.05]),
    "skt_p005": ("skt_v3/submission/submission_v3_tierA.zip", [28.57, 25.60, 29.74, 35.97]),
    "skt_p006": ("skt_v3/submission/submission_v3_team_fusion.zip", [21.73, 25.46, 27.70, 35.83]),
    "nayeem_v1": ("nayeem_v1/submission/submission.zip", [32.54, 38.12, 32.99, 44.01]),
    "nayeem_v3": ("nayeem_v3/submission/submission_v3_best_embeddings.zip", [24.21, 29.02, 31.36, 39.65]),
    "nayeem_v8": ("nayeem_v8_sota_submission/submission_v6_sota.zip", [25.20, 28.59, 31.77, 38.83]),
    # blind estimate before adding: 30.29 (real 28.45); the proxy labels it was tuned on said 17.17
    "nayeem_v10_superblend": ("nayeem_v10_disentangled/submission_v10_superblend.zip", [20.63, 26.17, 29.53, 37.47]),
    "skt_p009": ("subs/p009_team_fusion_p006_n10sb.zip", [20.83, 25.75, 28.31, 36.24]),
}


def pseudo_labels(labeller: Path) -> dict:
    sims = read_similarities(labeller)
    out = {}
    for k in LIST_KEYS:
        s = sims[k]
        order = np.argsort(-s.to_numpy(), kind="stable")
        y = np.zeros(len(s), dtype=int)
        y[order[: len(s) // 2]] = 1
        out[k] = pd.Series(y, index=s.index)
    return out


def proxy_eers(zip_path: Path, labels: dict) -> list[float]:
    sims = read_similarities(zip_path)
    return [100 * eer(labels[k].to_numpy(), sims[k].reindex(labels[k].index).to_numpy()) for k in LIST_KEYS]


def _anchored_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Line through the anchor (x[0], y[0]) = (0, labeller real EER); slope by least squares."""
    d = y[1:] - y[0]
    return float(x[1:] @ d / (x[1:] @ x[1:])), float(y[0])


def calibration(labeller: Path) -> dict:
    labels = pseudo_labels(labeller)
    lab_digest = sha1_file(labeller)
    rows, anchor = [], None
    for name, (path, real) in KNOWN.items():
        if not (REPO_ROOT / path).exists():
            continue
        # the labeller has proxy 0 by construction: it anchors the line (a candidate identical
        # to the labeller must get the labeller's real EER) but is never a LOO test point
        if sha1_file(REPO_ROOT / path) == lab_digest:
            anchor = {"name": name, "proxy": [0.0] * 4, "real": real}
            continue
        rows.append({"name": name, "proxy": proxy_eers(REPO_ROOT / path, labels), "real": real})
    if anchor is None:
        raise ValueError(f"labeller {labeller} has no known real dev EERs in KNOWN")
    fits, loo = {}, {}
    for c, cell in enumerate(CELLS):
        x = np.array([0.0] + [r["proxy"][c] for r in rows])
        y = np.array([anchor["real"][c]] + [r["real"][c] for r in rows])
        a, b = _anchored_fit(x, y)
        fits[cell] = (float(a), float(b))
        errs = []
        for i in range(1, len(x)):
            m = np.arange(len(x)) != i
            ai, bi = _anchored_fit(x[m], y[m])
            errs.append(abs(ai * x[i] + bi - y[i]))
        loo[cell] = float(np.mean(errs))
    overall_real = np.array([np.mean(r["real"]) for r in rows])
    overall_pred = np.array(
        [np.mean([fits[c][0] * r["proxy"][i] + fits[c][1] for i, c in enumerate(CELLS)]) for r in rows]
    )
    from scipy.stats import spearmanr

    return {
        "labeller": str(labeller),
        "anchor": anchor,
        "points": rows,
        "fits": fits,
        "loo_mae_per_cell": loo,
        "overall_spearman": float(spearmanr(overall_pred, overall_real)[0]),
    }


def estimate(zip_path: Path, labeller: Path) -> dict:
    cal = calibration(labeller)
    prox = proxy_eers(zip_path, pseudo_labels(labeller))
    est = [cal["fits"][c][0] * p + cal["fits"][c][1] for c, p in zip(CELLS, prox, strict=True)]
    return {
        "zip": str(zip_path),
        "proxy": dict(zip(CELLS, np.round(prox, 2).tolist(), strict=True)),
        "estimated_dev": dict(zip(CELLS, np.round(est, 2).tolist(), strict=True)),
        "estimated_overall": round(float(np.mean(est)), 2),
        "loo_mae_per_cell": {k: round(v, 2) for k, v in cal["loo_mae_per_cell"].items()},
        # a candidate that shares components with the labeller (e.g. a team fusion) lands between
        # the anchor and the nearest calibration point, where the line is least supported
        "near_labeller": [c for c, p in zip(CELLS, prox, strict=True) if p < NEAR],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.estimator")
    ap.add_argument("cmd", choices=["estimate", "calibrate"])
    ap.add_argument("zips", nargs="*")
    ap.add_argument("--labeller", default=str(LABELLER))
    a = ap.parse_args(argv)
    lab = Path(a.labeller)
    if a.cmd == "calibrate":
        print(json.dumps(calibration(lab), indent=1, default=float))
        return 0
    for z in a.zips:
        print(json.dumps(estimate(Path(z), lab), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
