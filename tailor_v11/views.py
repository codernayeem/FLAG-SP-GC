"""tailor_v11 step E (2026-11-03): more fixed face views at scoring time, existing encoders and member heads.

Views of the loose 224 image (after face_prep's resize, as tv2.flip): z90 = centre crop of the middle 90% (202 px)
resized back (PIL default filter to 224 for r224, bilinear to 160 for fn, as face_prep), z90f = its mirror.
Face block = L2(sum of L2 view embeddings) over {original, flip, z90, z90f} (the flip formula with four views);
arcface_r100 keeps its cached (already flip-averaged) block. Fixed per-input transforms, no statistic of any test set.

extract (GPU): views for the 14,201 dev + CV flag/MAV faces (tailor_v10/flip_extract.targets), all face encoders of
  p031, into tailor_data/work/views/<view>/<source>/<encoder>/ (tv2.flip.write format).
score (CPU): the 32 p031 member runs (16 holdout, 16 full) rescored with 4 views (tailor_v10/flip_score.score_member,
  suffix _v4); then the family vs p031 (rule tailor_v11/PLAN.md). Estimator = ground_truth_v0/new, not CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/views.py extract|score|eval
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
from tv1 import data as D  # noqa: E402
from tv2 import flip as FL  # noqa: E402

VROOT = D.REPO / "tailor_data" / "work" / "views"
VIEWS = ("z90", "z90f")
ZOOM = 0.90
P031_ENCS = ["clip_vith14", "clip_vitl14", "facenet", "farl_b16", "metaclip2_g14", "pe_core_g14", "pe_core_l14", "vggface_fc7"]


def zoom(imgs: dict, z: float) -> dict:
    from PIL import Image

    r = imgs["r224"]
    c = int(round(224 * z))
    a = (224 - c) // 2
    out = {"r224": np.empty_like(r), "fn": np.empty((len(r), 160, 160, 3), np.uint8)}
    for i in range(len(r)):
        im = Image.fromarray(r[i, a : a + c, a : a + c])
        out["r224"][i] = np.asarray(im.resize((224, 224)), np.uint8)
        out["fn"][i] = np.asarray(im.resize((160, 160), Image.BILINEAR), np.uint8)
    return out


def extract() -> None:
    import gc

    import torch
    from flip_extract import targets

    t = targets()
    print(f"targets: {len(t)} faces {t.source.value_counts().to_dict()}", flush=True)
    imgs = FL.load_images(t)
    zimgs = zoom(imgs, ZOOM)
    for which, encs in FL.PASSES.items():
        encs = [e for e in encs if e in P031_ENCS]
        if not encs:
            continue
        if all((VROOT / v / s / e / "emb.npy").exists() for v in VIEWS for e in encs for s in t.source.unique()):
            print(f"[{which}] done already", flush=True)
            continue
        m = FL.model(which)
        got = m(FL.prep(imgs, slice(0, FL.CHECK), False))
        refs = {}
        for e in encs:
            refs[e] = ref = np.concatenate([D.gather(s, e, g.sha1.to_numpy()) for s, g in t.iloc[: FL.CHECK].groupby("source", sort=False)])
            c = FL.cos(got[e], ref)
            print(f"[{which}] parity {e}: min cos {c.min():.4f}", flush=True)
            assert c.min() >= 0.999, f"{e}: recipe does not reproduce the cache"
        for v in VIEWS:
            res = {e: [] for e in encs}
            for a in range(0, len(t), 512):
                o = m(FL.prep(zimgs, slice(a, a + 512), v.endswith("f")))
                for e in encs:
                    res[e].append(np.asarray(o[e], np.float16))
            for e in encs:
                x = np.concatenate(res[e])
                cz = FL.cos(x[: FL.CHECK].astype(np.float32), refs[e])
                print(f"[{which}] {v} {e}: cos to original median {np.median(cz):.3f}", flush=True)
                for s, g in t.groupby("source"):
                    d = VROOT / v
                    old = FL.OUT
                    FL.OUT = d
                    try:
                        FL.write(s, e, g.sha1.to_numpy(), x[g.index.to_numpy()], float(c.min()))
                    finally:
                        FL.OUT = old
        del m
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", flush=True)


def view_gather(view: str, source: str, enc: str, sha1: np.ndarray) -> np.ndarray:
    old = FL.OUT
    FL.OUT = VROOT / view
    try:
        return FL.flip_gather(source, enc, sha1)
    finally:
        FL.OUT = old


def tta4(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    emb = [e for e in encoders if e not in D.ATTR]
    parts = []
    for e in emb:
        a = D.gather(source, e, sha1)
        if e not in FL.SELF_FLIPPED:
            a = a + FL.flip_gather(source, e, sha1) + sum(view_gather(v, source, e, sha1) for v in VIEWS)
            a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
        parts.append(a / np.sqrt(len(emb)))
    parts += [D.gather_attr(source, e, sha1) for e in encoders if e in D.ATTR]
    return np.concatenate(parts, axis=1)


def members() -> list[str]:
    import seeds as SD

    return [f"{k}_{t}" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]


def score() -> None:
    import flip_score as FS

    from tv1 import split as SP
    from tv2.family import member_snapshot
    from tv2.run import ROOT
    from tv2.system import snapshot

    FS.tta_features = tta4  # score_member reads its module-level tta_features
    names = members() + [f"{n}_full" for n in members()]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        fr = D.rows_table("face")
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        tta_rows = np.unique(trials.face[m])
        for n in names:
            if sorted((ROOT / "runs").glob(f"*_{n}_v4/result.json")):
                print(f"{n}: done already", flush=True)
                continue
            FS.score_member(n, trials, held, pairs, fr, tta_rows, "_v4")
    print("DONE", flush=True)


def evaluate() -> None:
    import cues as C

    from tv1 import estimate as E
    from tv1 import split as SP
    from tv1.run import cv_from_scores
    from tv2.family import mean_of, member_snapshot
    from tv2.system import snapshot

    out = D.REPO / "tailor_v11" / "runs"
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    rows = []
    for tag, suf in (("p031 (flip, 2 views)", "_flipb"), ("4 views (orig, flip, z90, z90f)", "_v4")):
        hold = [f"{n}{suf}" for n in members()]
        full = [f"{n}_full{suf}" for n in members()]
        with snapshot(member_snapshot(hold)):
            trials = SP.build_trials(SP.holdout_ids(0), 0)
        cv, dh = mean_of(hold, None)
        _, df = mean_of(full, None)
        z = E.write_dev_zip(pd.Series(df, index=pairs.index), pairs, out / f"e_{suf.strip('_')}_full.zip")
        est = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                             capture_output=True, text=True).stdout
        f = C.new_eer(df, pairs, lab)
        rows.append({"what": tag, "cv": cv_from_scores(cv, trials)["cv_overall"], "new_hold": C.new_eer(dh, pairs, lab)["overall"],
                     "new_full": f["overall"], **{f"full:{k}": v for k, v in f.items() if k != "overall"},
                     "zip_estimator": [ln for ln in est.splitlines() if "OVERALL" in ln.upper()][-1].strip()})
        print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(out / "views.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    {"extract": extract, "score": score, "eval": evaluate}[sys.argv[1]]()
