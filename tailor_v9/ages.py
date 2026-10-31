"""tailor_v9 step 6 (2026-10-31): stronger age signals for the age-agreement cue, on p026's cue-free similarity
(tailor_v9/cues.py), all from caches that exist already (frozen pretrained attribute models, no extraction):
face age MiVOLO v2 | InsightFace genderage | their mean; voice age audeering (6-layer) | aud24 | ridge on voice
embeddings | means. Every age is put on the MiVOLO face-age scale by a linear map fitted on per-identity mean ages of
TRAINING identities only (as tv1.attrs.age_calibration); the ridge is on that scale already. Cue = -|face - voice| / 10.

Fixed before results: selection on holdout CV over the grid below; the CV-best setting vs p026 (15.30 / new estimator
full 17.06): new-estimator full gain >= 0.2 with CV better = replacement candidate, 0.1-0.2 = upload candidate.

TV_ROOT=tailor_v7/x8 python tailor_v9/ages.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import cues as C
from tv1 import data as D
from tv1 import score as S
from tv1 import split as SP
from tv1.attrs import attr, fit_voice_age, voice_age_ridge
from tv1.run import cv_from_scores
from tv2.family import mean_of, member_snapshot
from tv2.system import snapshot

FACE = {"mivolo": ("face", "age"), "insight": ("face", "age2")}
VOICE = {"aud": ("voice", "age"), "aud24": ("voice", "age24")}
F_COMBOS = {"mivolo": ["mivolo"], "insight": ["insight"], "fmean": ["mivolo", "insight"]}
V_COMBOS = {"aud": ["aud"], "aud24": ["aud24"], "ridge": ["ridge"], "aud+aud24": ["aud", "aud24"],
            "aud+aud24+ridge": ["aud", "aud24", "ridge"]}
GRID = {"g_ng": [0.03, 0.06, 0.09, 0.12], "a_ng": [0.03, 0.045, 0.06, 0.075, 0.09], "a_g": [0.03, 0.045, 0.06, 0.075, 0.09]}


def id_means(mod: str, name: str, held: set, per_id: int = 20) -> pd.Series:
    rt = D.rows_table(mod)
    tr = rt[~rt.identity.isin(held)].sample(frac=1, random_state=0).groupby("identity").head(per_id)
    a = attr(mod, name, tr.source.to_numpy(), tr.sha1.to_numpy())
    return pd.Series(a, index=tr.identity.to_numpy()).groupby(level=0).mean()


def ages(held, trials, pairs) -> dict:
    """{source: (cv array, dev array)} on the MiVOLO face-age scale."""
    target = id_means("face", "age", held)
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    rows = {"face": (fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face]),
            "voice": (vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice])}
    ch = np.array(["challenge"] * len(pairs))
    dev = {"face": (ch, pairs.face_sha1.to_numpy()), "voice": (ch, pairs.voice_sha1.to_numpy())}
    out = {}
    for key, (mod, name) in {**FACE, **VOICE}.items():
        m = id_means(mod, name, held)
        j = m.index.intersection(target.index)
        b, a0 = np.polyfit(m[j].to_numpy(), target[j].to_numpy(), 1)
        out[key] = tuple(a0 + b * attr(mod, name, *src[mod]) for src in (rows, dev))
        print(f"{key}: map {a0:.2f} + {b:.2f} x, r(identity means) {np.corrcoef(m[j], target[j])[0, 1]:.3f}", flush=True)
    model = S._ridge_cached(frozenset(held), len(vr), fit_voice_age)
    out["ridge"] = tuple(voice_age_ridge(*src["voice"], model) for src in (rows, dev))
    return out


def main() -> None:
    full = [f"{n}_full" for n in C.P026]
    with snapshot(member_snapshot(C.P026 + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = ages(held, trials, pairs)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ng_cv = np.array([c.split("/")[1] == "no_gender" for c in trials.cell])
    ng_dev = pairs.track.to_numpy() == "no_gender"
    cv_h, dev_h = mean_of(C.P026, None)
    _, dev_f = mean_of(full, None)
    raw_cv = cv_h - C.add(0, cues["gen_cv"], cues["age_age_cv"], ng_cv, C.BASE)
    raw_h = dev_h - C.add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, C.BASE)
    raw_f = dev_f - C.add(0, cues["gen_dev"], cues["age_age_dev"], ng_dev, C.BASE)
    # sanity: the (mivolo, aud) map reproduces the Scorer's audeering calibration up to the 20-row sampling
    feat = {}
    for (fk, fl), (vk, vl) in itertools.product(F_COMBOS.items(), V_COMBOS.items()):
        f = [np.nanmean([ag[s][i] for s in fl], 0) for i in (0, 1)]
        v = [np.nanmean([ag[s][i] for s in vl], 0) for i in (0, 1)]
        feat[(fk, vk)] = [np.nan_to_num(-np.abs(f[i] - v[i]) / 10.0) for i in (0, 1)]
    d0 = np.abs(feat[("mivolo", "aud")][1] - cues["age_age_dev"]).max()
    print(f"check (mivolo, aud) vs Scorer age cue on dev: max diff {d0:.2e}", flush=True)
    rows = []
    for key, (fc, _) in feat.items():
        for vals in itertools.product(*GRID.values()):
            w = {"g_g": 0.0, **dict(zip(GRID, vals))}
            rows.append({"face": key[0], "voice": key[1], **w,
                         "cv": cv_from_scores(C.add(raw_cv, cues["gen_cv"], fc, ng_cv, w), trials)["cv_overall"]})
    df = pd.DataFrame(rows).sort_values("cv")
    df.to_csv(C.OUT / "ages_grid_cv.csv", index=False)

    def est(r):
        w = {k: r[k] for k in ("g_ng", "g_g", "a_ng", "a_g")}
        fd = feat[(r["face"], r["voice"])][1]
        h = C.new_eer(C.add(raw_h, cues["gen_dev"], fd, ng_dev, w), pairs, lab)
        f = C.new_eer(C.add(raw_f, cues["gen_dev"], fd, ng_dev, w), pairs, lab)
        return {"new_hold": h["overall"], "new_full": f["overall"], **{f"full:{k}": v for k, v in f.items() if k != "overall"}}

    pick = df.iloc[0].to_dict()
    best_combo = df.groupby(["face", "voice"]).head(1).to_dict("records")  # CV-best weights per age source (diagnostic)
    out = [{"what": "SELECTED (CV-best)", **pick, **est(pick)}] + [{"what": "per source", **r, **est(r)} for r in best_combo]
    res = pd.DataFrame(out)
    res.to_csv(C.OUT / "ages_top.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["g_g"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
