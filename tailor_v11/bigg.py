"""tailor_v11 step B (2026-11-03, USER "Start B"): OpenCLIP ViT-bigG/14 LAION-2B (`clip_bigg14`, pass fgen7) as a
third face variant. Members g_bg = each g_pemg config with metaclip2_g14 -> clip_bigg14 (seeds 0-2, holdout + full;
trained by sweeps/v11_b_bigg.sh). Everything is compared WITH face flip averaging (p031's scoring).

  flip   mirrored clip_bigg14 embeddings of the dev + CV faces (tv2.flip.extract, parity check on unflipped images)
  score  flip-scored twins `<member>_flipb` of the 8 g_bg runs (tailor_v10/flip_score.score_member)
  eval   3-seed families vs p031's 3-seed twin (g_peg_g09 + g_pemg, flip):
           fam12_bg = g_peg_g09 + g_pemg + g_bg   (bigG added as a third variant)
           fam8_bg  = g_peg_g09 + g_bg            (bigG in place of MetaCLIP2-G)
         Pre-registered pass (PLAN.md): new-estimator full gain >= 0.1 with CV not worse by > 0.1; then seeds 3-5 and
         the 6-seed comparison with the usual bar (>= 0.2 replacement). Estimator = ground_truth_v0/new, not CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/bigg.py CMD
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
NEW = [f"{k}_g_bg" for k in SD.KINDS]
FAMS = {"p031 3-seed twin (g_peg + g_pemg)": ("g_peg_g09", "g_pemg"),
        "fam12_bg (g_peg + g_pemg + g_bg)": ("g_peg_g09", "g_pemg", "g_bg"),
        "fam8_bg (g_peg + g_bg)": ("g_peg_g09", "g_bg"),
        "diag: g_pemg alone": ("g_pemg",),
        "diag: g_bg alone": ("g_bg",)}


def flip() -> None:
    import flip_extract as FE

    from tv2 import flip as FL

    t = FE.targets()
    print(f"targets: {len(t)} faces {t.source.value_counts().to_dict()}", flush=True)
    FL.extract(t, ["clip_bigg14"])
    print("DONE", flush=True)


def score() -> None:
    import flip_score as FS

    from tv1 import split as SP
    from tv2.family import member_snapshot
    from tv2.run import ROOT
    from tv2.system import snapshot

    names = NEW + [f"{n}_full" for n in NEW]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        fr = D.rows_table("face")
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        tta_rows = np.unique(trials.face[m])
        for n in names:
            if sorted((ROOT / "runs").glob(f"*_{n}_flipb/result.json")):
                print(f"{n}: done already", flush=True)
                continue
            FS.score_member(n, trials, held, pairs, fr, tta_rows, "_flipb")
    print("DONE", flush=True)


def evaluate() -> None:
    import cues as C

    from tv1 import estimate as E
    from tv1 import split as SP
    from tv1.run import cv_from_scores
    from tv2.family import mean_of, member_snapshot
    from tv2.system import snapshot

    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    rows = []
    for tag, tags in FAMS.items():
        hold = [f"{k}_{t}_flipb" for t in tags for k in SD.KINDS]
        full = [f"{k}_{t}_full_flipb" for t in tags for k in SD.KINDS]
        with snapshot(member_snapshot(hold)):
            trials = SP.build_trials(SP.holdout_ids(0), 0)
        cv, dh = mean_of(hold, None)
        _, df = mean_of(full, None)
        f = C.new_eer(df, pairs, lab)
        r = {"what": tag, "cv": cv_from_scores(cv, trials)["cv_overall"], "new_hold": C.new_eer(dh, pairs, lab)["overall"],
             "new_full": f["overall"], **{f"full:{k}": v for k, v in f.items() if k != "overall"}}
        if not tag.startswith("diag"):
            z = E.write_dev_zip(pd.Series(df, index=pairs.index), pairs, OUT / f"b_{tag.split()[0]}_full.zip")
            est = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                                 capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in est.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bigg.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    {"flip": flip, "score": score, "eval": evaluate}[sys.argv[1]]()
