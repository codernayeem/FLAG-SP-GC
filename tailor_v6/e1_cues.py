"""E1 (tailor_v6): language-blind age cues on p024 (USER 2026-10-25: no score term may depend on the list language).

TV_ROOT=tailor_v6 python tailor_v6/e1_cues.py [CV_FAMILY DEV_FAMILY TAG]
    default: fam6_d1 (holdout, CV) and fam6_d1_full_ageall (all ids, estimator) = p024 -> analysis/e1_cues.md

p024 scores = embedding cosine + 0.03 * P(same gender) [no_gender track] + 0.06 * age agreement [every list], with age
agreement = -|face age - calibrated voice age| / 10. The cues are additive, so each variant is
    family sim - 0.06 * (p024 age agreement) + w * (new age agreement) * reliability
and is applied identically to every pair of every list (no language, no list statistics). Pre-registered variants:
  voice age source  aud6 (p024: audeering 6-layer, linear map to face age on training ids) | aud24 (24-layer) |
                    ridge (regressor on our voice embeddings -> face age, training ids) | ens (mean of the three)
  cap c             agreement -min(|gap|, c) / 10: one bad age estimate cannot dominate the score
  w                 cue weight
  dur d0            reliability 1 - exp(-speech seconds / d0) of the voice-age estimate
  fgate t           reliability exp(-|MiVOLO age - InsightFace age| / t) of the face-age estimate
Every free setting (w, c, d0, t) is chosen on local CV only (holdout family). The estimator scores each variant once,
with its CV-chosen settings. Selection rule (written before the run): a variant replaces p024's cue only if its
estimator overall is at least 0.35 better (tailor_v2 noise) and its CV is not worse by more than 0.10.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from flag.metrics import eer
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.attrs import age_calibration, attr, fit_voice_age, voice_age_ridge
from tv2.system import snapshot

ROOT = D.REPO / "tailor_v6"
OUT = ROOT / "analysis"
SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}  # p024 = snapshot s2
AW = 0.06
W_GRID = (0.03, 0.06, 0.09, 0.12)
C_GRID = (None, 5.0, 8.0, 12.0, 16.0)
D_GRID = (1.0, 2.0, 4.0, 8.0)
T_GRID = (5.0, 10.0, 20.0, 40.0)


def find_run(name: str):
    c = sorted(d for r in ("tailor_v7", "tailor_v6", "tailor_v5") for d in (D.REPO / r / "runs").glob(f"*_{name}")
               if (d / "cv_sim.npy").exists())
    if not c:
        raise FileNotFoundError(name)
    return c[-1]


def cells(trials, s) -> dict[str, float]:
    out = {c: 100 * eer(trials.label[trials.cell == c], s[trials.cell == c]) for c in np.unique(trials.cell)}
    out["cv_overall"] = float(np.mean([out[c] for c in SP.CV_CELLS]))
    return out


def speech_seconds(vsrc: np.ndarray, vsha: np.ndarray) -> np.ndarray:
    out = np.full(len(vsha), np.nan, np.float32)
    for src in np.unique(vsrc):
        m = vsrc == src
        it = pd.read_parquet(D.FEAT / src / "items_voice.parquet", columns=["sha1", "speech"]).drop_duplicates("sha1")
        out[m] = it.set_index("sha1").speech.reindex(vsha[m]).to_numpy(np.float32)
    return np.nan_to_num(out, nan=0.0)


def main(cv_name: str, dev_name: str, tag: str) -> None:
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        cal6 = age_calibration(held)
        cal24 = age_calibration(held, voice_age="age24")
        ridge = fit_voice_age(held)
    pairs = D.dev_pairs()
    ch = np.array(["challenge"] * len(pairs))
    sides = {
        "cv": (fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
               vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]),
        "dev": (ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy()),
    }
    feat = {}
    for k, (fs, fh, vs, vh) in sides.items():
        fa = attr("face", "age", fs, fh)
        v6 = cal6[0] + cal6[1] * attr("voice", "age", vs, vh)
        v24 = cal24[0] + cal24[1] * attr("voice", "age24", vs, vh)
        vrg = voice_age_ridge(vs, vh, ridge)
        va = {"aud6": v6, "aud24": v24, "ridge": vrg, "ens": np.nanmean(np.stack([v6, v24, vrg]), 0)}
        feat[k] = {"gap": {s: np.abs(fa - v) for s, v in va.items()},
                   "speech": speech_seconds(vs, vh),
                   "fdis": np.abs(fa - attr("face", "age2", fs, fh))}
    base = {"cv": np.load(find_run(cv_name) / "cv_sim.npy").astype(np.float64)}
    dv = pd.read_parquet(find_run(dev_name) / "dev_sim.parquet")
    assert (dv.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all()
    base["dev"] = dv.sim.to_numpy(np.float64)
    # remove p024's own age term (audeering 6-layer, linear, w 0.06) from both sides
    for k in base:
        base[k] = base[k] - AW * np.nan_to_num(-feat[k]["gap"]["aud6"] / 10.0)

    def score(k: str, src: str, w: float, cap: float | None, d0: float | None, t: float | None) -> np.ndarray:
        g = feat[k]["gap"][src]
        g = g if cap is None else np.minimum(g, cap)
        rel = np.ones(len(g))
        if d0 is not None:
            rel = rel * (1 - np.exp(-feat[k]["speech"] / d0))
        if t is not None:
            rel = rel * np.exp(-np.nan_to_num(feat[k]["fdis"], nan=1e3) / t)
        return base[k] + w * np.nan_to_num(-g / 10.0) * rel

    def cv_of(*a) -> float:
        return cells(trials, score("cv", *a))["cv_overall"]

    variants = [("p024 (aud6, w 0.06)", ("aud6", AW, None, None, None)), ("no age cue", ("aud6", 0.0, None, None, None))]
    for src in ("aud6", "aud24", "ridge", "ens"):
        if src != "aud6":
            variants.append((f"{src}, w 0.06", (src, AW, None, None, None)))
        best = min(itertools.product(W_GRID, C_GRID), key=lambda wc: cv_of(src, wc[0], wc[1], None, None))
        variants.append((f"{src}, w {best[0]} cap {best[1]} (CV)", (src, best[0], best[1], None, None)))
    d0 = min(D_GRID, key=lambda d: cv_of("aud6", AW, None, d, None))
    variants.append((f"aud6, w 0.06, dur d0 {d0} (CV)", ("aud6", AW, None, d0, None)))
    t = min(T_GRID, key=lambda x: cv_of("aud6", AW, None, None, x))
    variants.append((f"aud6, w 0.06, fgate t {t} (CV)", ("aud6", AW, None, None, t)))

    rows = []
    (OUT / "e1").mkdir(parents=True, exist_ok=True)
    for i, (name, a) in enumerate(variants):
        r = {"variant": name, **{c: round(v, 2) for c, v in cells(trials, score("cv", *a)).items()}}
        zp = E.write_dev_zip(pd.Series(score("dev", *a), index=pairs.index), pairs, OUT / "e1" / f"{tag}_v{i:02d}.zip")
        r.update({f"est_{c}": round(v, 2) for c, v in E.estimate(zp).items()})
        r["zip"] = zp.name
        rows.append(r)
        print(f"{name}: CV {r['cv_overall']} EST {r['est_overall']}", flush=True)
    t = pd.DataFrame(rows)
    ref = t.iloc[0]
    ok = t[(t.est_overall <= ref.est_overall - 0.35) & (t.cv_overall <= ref.cv_overall + 0.10)]
    verdict = (f"PASS: {ok.sort_values('est_overall').iloc[0].variant}" if len(ok)
               else "no variant passes the rule: keep p024's cue")
    md = [f"# E1 language-blind age cues on {dev_name} ({pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          f"CV: holdout family {cv_name}. est_*: all-identity family {dev_name}, ground-truth estimator (NOT CodaBench).",
          "Every variant is applied the same way to every list. Settings in brackets (CV) were chosen on local CV only.",
          "Rule: estimator at least 0.35 better than row 1 and CV not worse by more than 0.10.", "",
          t[["variant", "cv_overall", "est_ng_en", "est_ng_bn", "est_g_en", "est_g_bn", "est_overall", "zip"]]
          .to_markdown(index=False), "", f"Verdict: {verdict}", "", "Per CV cell:", "",
          t.drop(columns=[c for c in t if c.startswith("est_")] + ["zip"]).to_markdown(index=False)]
    (OUT / f"e1_cues_{tag}.md").write_text("\n".join(md) + "\n")
    print(verdict)
    print(f"wrote {OUT / f'e1_cues_{tag}.md'}")


if __name__ == "__main__":
    a = sys.argv[1:] or ["fam6_d1", "fam6_d1_full_ageall", "p024"]
    main(*a)
