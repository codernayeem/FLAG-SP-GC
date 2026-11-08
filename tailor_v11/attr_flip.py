"""tailor_v11 step F (2026-11-03): flip averaging for the FACE ATTRIBUTE models of the cues (MiVOLO v2 age and P(male),
insightface genderage), existing frozen models, no training.

extract (GPU): the tailor_v0 fattr recipe (tailor.attributes.FaceAttrGPU on the loose BGR image) on the horizontally
  mirrored image, for the same 14,201 faces as the embedding flip (dev + CV flag/MAV faces, tv2.flip targets of
  tailor_v10/flip_extract.py). Parity first: the unflipped images must reproduce the cache (|diff| small, see below).
  Output tailor_data/work/flip/<source>/<attr encoder>/ (index.parquet, emb.npy float32 raw columns, meta.json).
eval (CPU): p031's members (flip-scored twins) with the gender and age cue terms recomputed from the MEAN of the
  original and mirrored face attributes (the voice side and every training-row statistic unchanged: the voice->face
  age map is fitted on training identities, whose faces keep their original estimates). p031 cue weights, and the
  p028 agecon setting on top, no re-tuning. Rule as tailor_v11/PLAN.md (vs p031: new-estimator full gain >= 0.2 with
  CV not worse by > 0.1 = replacement, 0.1-0.2 = candidate). Estimator = ground_truth_v0/new, not CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/attr_flip.py extract|eval
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
from tv1 import data as D  # noqa: E402
from tv2.flip import OUT  # noqa: E402

ENCS = ("mivolo_v2", "insightface_genderage")
RUNS = D.REPO / "tailor_v11" / "runs"


def load_bgr(t: pd.DataFrame) -> list[np.ndarray]:
    """Loose BGR images (tailor.media.face_prep 'bgr') in target order, file content sha1 checked."""
    from tailor.media import face_prep, load_image_bytes

    out: list = [None] * len(t)
    zips: dict[str, zipfile.ZipFile] = {}
    for src, sub in t.groupby("source"):
        items = pd.read_parquet(D.FEAT / src / "items_face.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(D.FEAT / src / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(sub.sha1).to_numpy()
        assert not pd.isna(uid).any(), f"{src}: sha1 without item"
        for i, u, sha in zip(sub.index, uid, sub.sha1, strict=True):
            row = man.loc[u]
            if row.loader == "zip":
                z = zips.get(row.container) or zips.setdefault(row.container, zipfile.ZipFile(row.container))
                data = z.read(row.ref)
            else:
                data = Path(row.ref).read_bytes()
            assert hashlib.sha1(data).hexdigest() == sha, f"{src} {u}: content changed"
            out[i] = face_prep(load_image_bytes(data))["bgr"]
        print(f"  loaded {src}: {len(sub)}", flush=True)
    return out


def extract() -> None:
    from flip_extract import targets

    from tailor.attributes import FaceAttrGPU

    t = targets()
    if all((OUT / s / e / "emb.npy").exists() for e in ENCS for s in t.source.unique()):
        print("done already", flush=True)
        return
    print(f"targets: {len(t)} faces {t.source.value_counts().to_dict()}", flush=True)
    imgs = load_bgr(t)
    m = FaceAttrGPU()
    n = 64
    got = m([{"bgr": np.ascontiguousarray(x)} for x in imgs[:n]])
    par = {}
    for e in ENCS:
        ref = np.concatenate([D.cache_emb(s, e)[D.cache_index(s, e).reindex(g.sha1).to_numpy().astype(np.int64)]
                              for s, g in t.iloc[:n].groupby("source", sort=False)]).astype(np.float32)
        d = np.abs(got[e] - ref).max(0)
        par[e] = d.tolist()
        print(f"parity {e}: max |diff| per column {np.round(d, 4).tolist()}", flush=True)
        # fp16 MiVOLO and SCRFD/ORT on another batch composition: age within 1 year, p within 0.02
        assert d[[j for j, c in enumerate(FACE_COLS[e]) if c == "age"]].max() < 1.0, f"{e}: age parity"
        assert d[[j for j, c in enumerate(FACE_COLS[e]) if c == "p"]].max() < 0.02, f"{e}: p parity"
    res = {e: [] for e in ENCS}
    for a in range(0, len(t), 256):
        o = m([{"bgr": np.ascontiguousarray(x[:, ::-1])} for x in imgs[a : a + 256]])
        for e in ENCS:
            res[e].append(np.asarray(o[e], np.float32))
        print(f"{min(a + 256, len(t))} / {len(t)}", flush=True)
    for e in ENCS:
        x = np.concatenate(res[e])
        for s, g in t.groupby("source"):
            d = OUT / s / e
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "emb.npy", x[g.index.to_numpy()])
            pd.DataFrame({"sha1": g.sha1.to_numpy(), "emb_row": np.arange(len(g))}).to_parquet(d / "index.parquet")
            (d / "meta.json").write_text(json.dumps({
                "encoder": e, "transform": "horizontal flip of the loose image, then the tailor_v0 fattr recipe",
                "columns": FACE_COLS[e], "parity_unflipped_max_abs": par[e],
                "date": datetime.now(timezone.utc).isoformat(), "faces": len(g)}, indent=1))
    print("DONE", flush=True)


FACE_COLS = {"mivolo_v2": ["age", "p"], "insightface_genderage": ["p", "age"]}


def flip_attr(enc: str, col: int, sources: np.ndarray, sha1: np.ndarray) -> np.ndarray:
    """Mirrored-image attribute per row, NaN where no mirrored estimate exists (training rows)."""
    out = np.full(len(sha1), np.nan, np.float32)
    for src in np.unique(sources):
        p = OUT / src / enc / "index.parquet"
        if not p.exists():
            continue
        idx = pd.read_parquet(p)
        rows = pd.Series(idx.emb_row.to_numpy(), index=idx.sha1.to_numpy()).reindex(sha1[sources == src]).to_numpy()
        ok = ~np.isnan(rows.astype(float))
        v = np.full(len(rows), np.nan, np.float32)
        v[ok] = np.load(OUT / src / enc / "emb.npy")[rows[ok].astype(np.int64), col]
        out[sources == src] = v
    return out


def patch(age: bool, gender: bool) -> None:
    """Face age (tv1.attrs.attr face/age = MiVOLO col 0) and face P(male) (tv1.data.p_male face = MiVOLO col 1):
    mean of original and mirrored estimate where a mirrored one exists."""
    import tv1.attrs as A

    orig_attr, orig_pm = A.attr.__wrapped__ if hasattr(A.attr, "__wrapped__") else A.attr, D.p_male

    def attr(modality, name, sources, sha1):
        x = orig_attr(modality, name, sources, sha1)
        if age and modality == "face" and name == "age":
            enc, col = A.COLS["face"]["age"]
            f = flip_attr(enc, col, np.asarray(sources), np.asarray(sha1))
            x = np.where(np.isnan(f), x, (x + f) / 2).astype(np.float32)
        return x

    def p_male(modality, sources, sha1):
        x = orig_pm(modality, sources, sha1)
        if gender and modality == "face":
            enc, col = D.PMALE["face"]
            f = flip_attr(enc, col, np.asarray(sources), np.asarray(sha1))
            x = np.where(np.isnan(f), x, (x + f) / 2).astype(np.float32)
        return x

    attr.__wrapped__ = orig_attr
    A.attr = attr
    D.p_male = p_male


def evaluate() -> None:
    import cues as C
    import seeds as SD
    from agecon import FIXED
    from track import BASE

    import tv1.attrs as A
    from tv1 import estimate as E
    from tv1 import split as SP
    from tv1.run import cv_from_scores
    from tv2.family import mean_of, member_snapshot
    from tv2.system import snapshot

    mem = [f"{k}_{t}" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]
    hold, full = [f"{n}_flipb" for n in mem], [f"{n}_full_flipb" for n in mem]
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    orig_attr, orig_pm = A.attr, D.p_male
    terms = {}
    with snapshot(member_snapshot(hold + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        for tag, (a, g) in {"orig": (False, False), "age": (True, False), "gender": (False, True), "both": (True, True)}.items():
            A.attr, D.p_male = orig_attr, orig_pm
            patch(a, g)
            import ages as AG

            AG.attr = A.attr  # ages.py imported attr by name
            terms[tag] = C.cue_terms(held, trials, pairs)
            ag = AG.ages(held, trials, pairs)
            terms[tag]["sv"] = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0))
                                for i in (0, 1, 1)]
        A.attr, D.p_male = orig_attr, orig_pm
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv_h, dev_h = mean_of(hold, None)
    _, dev_f = mean_of(full, None)
    o = terms["orig"]
    raw = (cv_h - C.add(0, o["gen_cv"], o["age_age_cv"], ng_cv, BASE), dev_h - C.add(0, o["gen_dev"], o["age_age_dev"], ng_dev, BASE),
           dev_f - C.add(0, o["gen_dev"], o["age_age_dev"], ng_dev, BASE))
    ng = (ng_cv, ng_dev, ng_dev)
    rows = []
    for tag, tt in terms.items():
        for conf in (False, True):
            w = {**BASE, "a_ng": FIXED[2], "a_g": FIXED[3]} if conf else BASE
            s = []
            for i, (g, a) in enumerate(((tt["gen_cv"], tt["age_age_cv"]), (tt["gen_dev"], tt["age_age_dev"]),
                                        (tt["gen_dev"], tt["age_age_dev"]))):
                c = 1.0 / (1.0 + (tt["sv"][i] / FIXED[1]) ** 2) if conf else 1.0
                s.append(C.add(raw[i], g, a * c, ng[i], w))
            h, f = C.new_eer(s[1], pairs, lab), C.new_eer(s[2], pairs, lab)
            name = f"{tag}{'+agecon' if conf else ''}"
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, RUNS / f"f_{name}_full.zip")
            est = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                                 capture_output=True, text=True).stdout
            r = {"face_attr_flip": tag, "agecon": conf, "cv": cv_from_scores(s[0], trials)["cv_overall"],
                 "new_hold": h["overall"], "new_full": f["overall"], **{f"full:{k}": v for k, v in f.items() if k != "overall"},
                 "zip_estimator": [ln for ln in est.splitlines() if "OVERALL" in ln.upper()][-1].strip()}
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RUNS / "attr_flip.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    {"extract": extract, "eval": evaluate}[sys.argv[1]]()
