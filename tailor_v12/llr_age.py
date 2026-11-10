"""tailor_v12 step 1 (2026-11-10, USER "Write it in tailor v12 plan. then do 1."): the age cue of p032 as a fitted
likelihood ratio. CPU only, no training. Design fixed before any result in tailor_v12/PLAN.md step 1.

p032 age term = 0.06 x c x (-|g| / 10), g = a_f - a_v (MiVOLO face age - calibrated audeering 6-layer voice age),
c = 1 / (1 + (sv / 8)^2), sv = std of the 3 voice-age estimates (aud, aud24, ridge), on both tracks.
New term = lambda x T, T = log N(g; alpha + beta a_v, s0^2 + k sv^2) - log N(g; m_d, s_d^2), all parameters fitted
on random (face row, voice row) pairs of TRAINING identities (Scorer `held` ids and augmented rows excluded);
lambda: std(lambda T) = std(p032 age term) over all CV trials. Missing ages -> T = 0.
PRIMARY replaces p032 only by the bar (full gain >= 0.2, CV not worse by > 0.1, holdout not contradicting, seed
halves the same way). Diagnostics a-d (PLAN.md) are report only. Estimator = ground_truth_v0/new, NOT CodaBench.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice python tailor_v12/llr_age.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import ages as AG  # noqa: E402
import cues as C  # noqa: E402
import seeds as SD  # noqa: E402
from track import BASE  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import score as S  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.attrs import attr, fit_voice_age, voice_age_ridge  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import mean_of, member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v12" / "runs"
MEM = [f"{k}_{t}" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]
S0 = 8.0
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
PER_ID, N_MAX = 4, 150_000
LAMBDA_GRID = (0.5, 0.75, 1.0, 1.25, 1.5)


def conf(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (s / S0) ** 2)


def maps(held) -> dict:
    """Linear maps of each voice-age output to the MiVOLO face-age scale, exactly as tailor_v9 ages.ages."""
    target = AG.id_means("face", "age", held)
    out = {}
    for key, (mod, name) in AG.VOICE.items():
        m = AG.id_means(mod, name, held)
        j = m.index.intersection(target.index)
        b, a0 = np.polyfit(m[j].to_numpy(), target[j].to_numpy(), 1)
        out[key] = (a0, b)
    return out


def train_pairs(held, mp: dict, model: dict) -> dict:
    """Random same-identity and different-identity (face row, voice row) pairs of training identities, with a_f,
    a_v (calibrated 6-layer), sv. Up to PER_ID pairs per identity; different pairs = the same rows, voices permuted."""
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    fr = fr[~fr.identity.isin(held) & ~fr.aug.to_numpy()].sample(frac=1, random_state=0)
    vr = vr[~vr.identity.isin(held) & ~vr.aug.to_numpy()].sample(frac=1, random_state=1)
    f = fr.groupby("identity").head(PER_ID).assign(k=lambda d: d.groupby("identity").cumcount())
    v = vr.groupby("identity").head(PER_ID).assign(k=lambda d: d.groupby("identity").cumcount())
    same = f.merge(v, on=["identity", "k"], suffixes=("_f", "_v"))
    if len(same) > N_MAX:
        same = same.sample(N_MAX, random_state=2)
    same = same.reset_index(drop=True)
    perm = np.random.default_rng(3).permutation(len(same))
    diff = pd.DataFrame({"identity_f": same.identity.to_numpy(), "source_f": same.source_f.to_numpy(),
                         "sha1_f": same.sha1_f.to_numpy(), "identity_v": same.identity.to_numpy()[perm],
                         "source_v": same.source_v.to_numpy()[perm], "sha1_v": same.sha1_v.to_numpy()[perm]})
    diff = diff[diff.identity_f != diff.identity_v]
    out = {}
    for name, t in (("same", same), ("diff", diff)):
        fs, fh = t.source_f.to_numpy(), t.sha1_f.to_numpy()
        vs, vh = t.source_v.to_numpy(), t.sha1_v.to_numpy()
        af = attr("face", "age", fs, fh).astype(np.float64)
        est = {k: mp[k][0] + mp[k][1] * attr(*AG.VOICE[k], vs, vh).astype(np.float64) for k in AG.VOICE}
        est["ridge"] = voice_age_ridge(vs, vh, model).astype(np.float64)
        st = np.stack([est["aud"], est["aud24"], est["ridge"]])
        ok = np.isfinite(af) & np.isfinite(est["aud"])
        out[name] = {"af": af[ok], "av": est["aud"][ok], "sv": np.nan_to_num(np.nanstd(st, 0))[ok],
                     "n_ids": t.identity_f.nunique() if name == "diff" else t.identity.nunique()}
    return out


def fit_same(g, av, sv, hetero: bool = True) -> dict:
    """ML fit of g ~ N(alpha + beta av, s0^2 + k sv^2) (k = 0 if not hetero)."""
    def nll(p):
        mu = p[0] + p[1] * av
        var = np.exp(2 * p[2]) + (np.exp(p[3]) * sv ** 2 if hetero else 0.0)
        return 0.5 * np.mean(np.log(var) + (g - mu) ** 2 / var)

    x0 = np.array([np.mean(g), 0.0, np.log(np.std(g)), np.log(0.5)])
    r = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-9})
    return {"alpha": r.x[0], "beta": r.x[1], "s0": float(np.exp(r.x[2])), "k": float(np.exp(r.x[3])) if hetero else 0.0,
            "nll": float(r.fun), "ok": bool(r.success)}


def log_same(p, g, av, sv):
    var = p["s0"] ** 2 + p["k"] * sv ** 2
    return -0.5 * (np.log(2 * np.pi * var) + (g - p["alpha"] - p["beta"] * av) ** 2 / var)


def log_norm(x, m, s):
    return -0.5 * (np.log(2 * np.pi * s * s) + (x - m) ** 2 / (s * s))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hold = [f"{n}_flipb" for n in MEM]
    full = [f"{n}_full_flipb" for n in MEM]
    with snapshot(member_snapshot(hold + full)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
        mp = maps(held)
        model = S._ridge_cached(frozenset(held), len(D.rows_table("voice")), fit_voice_age)
        tp = train_pairs(held, mp, model)
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    ngs = (np.array([c.split("/")[1] == "no_gender" for c in trials.cell]),) + (pairs.track.to_numpy() == "no_gender",) * 2
    idx = (0, 1, 1)  # cv, dev (holdout runs), dev (full runs)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    af = [ag["mivolo"][i] for i in idx]
    av = [ag["aud"][i] for i in idx]
    sv = [np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0)) for i in idx]
    g = [af[i] - av[i] for i in range(3)]
    ok = [np.isfinite(x) for x in g]
    chk = max(np.abs(np.nan_to_num(-np.abs(g[i]) / 10.0) - age[i]).max() for i in range(3))
    print(f"check: gap from ages vs the Scorer's age term: max |d| {chk:.2e}; missing ages CV {np.mean(~ok[0]):.4f}, "
          f"dev {np.mean(~ok[1]):.4f}", flush=True)

    # ---- fits on training identities only
    s_, d_ = tp["same"], tp["diff"]
    gs, gd = s_["af"] - s_["av"], d_["af"] - d_["av"]
    print(f"training pairs: same {len(gs):,} ({s_['n_ids']:,} ids), different {len(gd):,}", flush=True)
    p_het = fit_same(gs, s_["av"], s_["sv"], True)
    p_hom = fit_same(gs, s_["av"], s_["sv"], False)
    m_d, s_d = float(np.mean(gd)), float(np.std(gd))
    kde = gaussian_kde(np.random.default_rng(4).choice(d_["af"], size=min(20000, len(d_["af"])), replace=False))
    fits = {"same_hetero": p_het, "same_homo": p_hom, "diff": {"m_d": m_d, "s_d": s_d}, "maps": mp,
            "n_same": len(gs), "n_diff": len(gd)}
    print("fits:", json.dumps(fits, default=float), flush=True)
    # check: same-pair spread on training pairs vs CV positives (ridge in-sample on training rows)
    pos = trials.label.astype(bool)
    gp = g[0][pos & ok[0]]
    print(f"check spread: same-pair gap sd training {np.std(gs):.2f} y (sv median {np.median(s_['sv']):.2f}) vs CV "
          f"positives {np.std(gp):.2f} y (sv median {np.median(sv[0][pos]):.2f}); different sd {s_d:.2f} y", flush=True)

    def term(kind: str, i: int) -> np.ndarray:
        gi, avi, svi = np.nan_to_num(g[i]), np.nan_to_num(av[i]), sv[i]
        if kind == "primary":
            t = log_same(p_het, gi, avi, svi) - log_norm(gi, m_d, s_d)
        elif kind == "homo":
            t = log_same(p_hom, gi, avi, svi) - log_norm(gi, m_d, s_d)
        elif kind == "same_only":
            t = log_same(p_het, gi, avi, svi)
        elif kind == "face_prior":
            t = log_same(p_het, gi, avi, svi) - np.log(np.maximum(kde(np.nan_to_num(af[i])), 1e-12))
        else:
            raise ValueError(kind)
        return np.where(ok[i], t, 0.0)

    p032_term = [age[i] * conf(sv[i]) for i in range(3)]  # unweighted (C.add multiplies by 0.06)
    lam = {k: float(np.std(p032_term[0]) / np.std(term(k, 0))) for k in ("primary", "homo", "same_only", "face_prior")}
    print("lambda (x 0.06 inside the cue weight):", {k: round(v, 5) for k, v in lam.items()}, flush=True)

    def sims(names_h, names_f):
        cv, dh = mean_of(names_h, None)
        _, df = mean_of(names_f, None)
        base = [C.add(0, gen[i], age[i], ngs[i], BASE) for i in range(3)]  # member sims carry the plain cues
        return [s - b for s, b in zip((cv, dh, df), base, strict=True)]

    rows = []

    def report(tag, raw, agt, zname=None, group="all"):
        s = [C.add(raw[i], gen[i], agt[i], ngs[i], BASE) for i in range(3)]
        f = C.new_eer(s[2], pairs, lab)
        r = {"group": group, "what": tag, "cv": cv_from_scores(s[0], trials)["cv_overall"],
             "hold": C.new_eer(s[1], pairs, lab)["overall"], "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    def new(kind, mult=1.0):
        return [lam[kind] * mult * term(kind, i) for i in range(3)]

    raw = sims(hold, full)
    report("p032 (reconstructed; logged CV 15.21 / full 15.91)", raw, p032_term, "llr_p032_check.zip")
    report("PRIMARY llr (hetero same / gap-only different)", raw, new("primary"), "llr_primary_full.zip")
    report("diag a: homoscedastic same (no sv)", raw, new("homo"))
    report("diag b: same-identity part only", raw, new("same_only"))
    report("diag c: different = face-age density (KDE)", raw, new("face_prior"))
    cvs = {m: cv_from_scores(C.add(raw[0], gen[0], new("primary", m)[0], ngs[0], BASE), trials)["cv_overall"]
           for m in LAMBDA_GRID}
    best = min(cvs, key=cvs.get)
    print("diag d: CV by lambda multiplier", {m: round(v, 3) for m, v in cvs.items()}, flush=True)
    report(f"diag d: PRIMARY, lambda x {best} (CV-chosen)", raw, new("primary", best))
    for half, keep in (("seeds 0-2", lambda n: "s345" not in n), ("seeds 3-5", lambda n: "s345" in n)):
        r_h = sims([n for n in hold if keep(n)], [n for n in full if keep(n)])
        report("p032", r_h, p032_term, group=half)
        report("PRIMARY", r_h, new("primary"), group=half)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "llr_age.csv", index=False)
    (OUT / "llr_age_fits.json").write_text(json.dumps({**fits, "lambda": lam, "cv_by_lambda": cvs}, indent=1,
                                                      default=float))
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
