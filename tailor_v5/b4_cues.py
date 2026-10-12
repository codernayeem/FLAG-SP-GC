"""B4b (tailor_v5): attribute-cue variants on p021 (fam6_add100ft), CV (holdout family) + estimator (all-id family).

TV_ROOT=tailor_v5 python tailor_v5/b4_cues.py      -> tailor_v5/analysis/b4_cues.md, zips in analysis/b4/

The family similarity is embedding cosine + 0.03 * P(same gender) [no_gender lists] + 0.06 * age agreement [all lists].
Both cues are additive, so each variant is: family sim - original cue(s) + new cue(s).
  Language-gated (list metadata, like the track):  age cue off on Bangla lists; gender cue off on Bangla lists; both.
  Language-free (per pair, fixed pretrained models, no test statistics):
    agegate_t   age cue x exp(-|age6 - age24| / t): down-weighted when the two audeering voice-age models disagree
    ridge       voice age from the ridge regressor on our voice embeddings (tv1.attrs.fit_voice_age, training ids only)
                instead of audeering
t is chosen on CV only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from b4_attr import AW, GW, OUT, SNAP, cells, find_run
from tv1 import data as D
from tv1 import estimate as E
from tv1 import split as SP
from tv1.attrs import age_agreement, age_calibration, attr, fit_voice_age, voice_age_ridge
from tv2.system import snapshot

T_GRID = (2.0, 5.0, 10.0, 20.0)


def main() -> None:
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        calib = age_calibration(held)
        calib24 = age_calibration(held, voice_age="age24")
        ridge = fit_voice_age(held)
    pairs = D.dev_pairs()
    ch = np.array(["challenge"] * len(pairs))
    sides = {
        "cv": (fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
               vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice],
               np.array([c.split("/")[1] for c in trials.cell]), np.zeros(len(trials.label), bool)),
        "dev": (ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy(), pairs.track.to_numpy(),
                pairs.lang.to_numpy() == "Bangla"),
    }
    base, cue = {}, {}
    for k, (fs, fh, vs, vh, tr, bn) in sides.items():
        g = (lambda a, b: a * b + (1 - a) * (1 - b))(D.p_male("face", fs, fh), D.p_male("voice", vs, vh))
        a = age_agreement(fs, fh, vs, vh, calib)
        v6 = calib[0] + calib[1] * attr("voice", "age", vs, vh)
        v24 = calib24[0] + calib24[1] * attr("voice", "age24", vs, vh)
        fa = attr("face", "age", fs, fh)
        cue[k] = {"g": GW * g * (tr == "no_gender"), "a": AW * a, "bn": bn, "dis": np.nan_to_num(np.abs(v6 - v24)),
                  "ridge": AW * np.nan_to_num(-np.abs(fa - voice_age_ridge(vs, vh, ridge)) / 10.0)}
    cv_sys = np.load(find_run("fam6_add100ft") / "cv_sim.npy").astype(np.float64)
    dv = pd.read_parquet(find_run("fam6_add100ft_full") / "dev_sim.parquet")
    assert (dv.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all()
    base = {"cv": cv_sys, "dev": dv.sim.to_numpy(np.float64)}

    def variant(k: str, name: str) -> np.ndarray:
        c, s = cue[k], base[k]
        if name == "p021 as submitted":
            return s
        if name == "age cue off on Bangla":
            return s - c["a"] * c["bn"]
        if name == "gender cue off on Bangla":
            return s - c["g"] * c["bn"]
        if name == "both cues off on Bangla":
            return s - (c["a"] + c["g"]) * c["bn"]
        if name == "no age cue":
            return s - c["a"]
        if name.startswith("agegate"):
            t = float(name.split("_")[1])
            return s - c["a"] + c["a"] * np.exp(-c["dis"] / t)
        if name == "ridge age cue":
            return s - c["a"] + c["ridge"]
        raise KeyError(name)

    gate = {t: cells(trials, variant("cv", f"agegate_{t}"))["cv_overall"] for t in T_GRID}
    t_best = min(gate, key=gate.get)
    names = ["p021 as submitted", "age cue off on Bangla", "gender cue off on Bangla", "both cues off on Bangla",
             "no age cue", f"agegate_{t_best}", "ridge age cue"]
    rows = []
    for n in names:
        r = {"variant": n, **{k: round(v, 2) for k, v in cells(trials, variant("cv", n)).items()}}
        zp = E.write_dev_zip(pd.Series(variant("dev", n), index=pairs.index), pairs,
                             OUT / "b4" / f"p021_{n.replace(' ', '_')}.zip")
        r.update({f"est_{k}": round(v, 2) for k, v in E.estimate(zp).items()})
        rows.append(r)
        print(n, r["cv_overall"], r["est_overall"], flush=True)
    t = pd.DataFrame(rows)
    md = [f"# B4b cue variants on p021 ({pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          "CV: holdout family fam6_add100ft (language-gated variants equal the original on CV: CV has no Bangla lists).",
          "est_*: all-identity family fam6_add100ft_full, ground-truth estimator (NOT CodaBench).",
          f"age-gate t on CV overall: {gate}", "",
          t[["variant", "cv_overall", "est_ng_en", "est_ng_bn", "est_g_en", "est_g_bn", "est_overall"]].to_markdown(index=False),
          "", "Per CV cell:", "", t.drop(columns=[c for c in t if c.startswith("est_")]).to_markdown(index=False)]
    (OUT / "b4_cues.md").write_text("\n".join(md) + "\n")
    print(f"wrote {OUT / 'b4_cues.md'}")


if __name__ == "__main__":
    main()
