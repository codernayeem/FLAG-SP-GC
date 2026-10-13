"""Phase 3 effect analysis (training/CV data only; no dev or eval inputs).

python -m tv2.analysis headroom RUN_NAME       per-cell CV EER with per-identity mean embeddings (face / voice / both)
python -m tv2.analysis probes [--n 40000]     per encoder: gender (logistic) and age (ridge) probes on training ids,
                                              scored on held-out ids, plus within-modality identity EER
python -m tv2.analysis errors RUN_NAME        CV gender-cell EER by face-voice age gap and by source

Writes markdown tables to tailor_v2/analysis/<kind>[_RUN].md.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import torch

from flag.metrics import eer
from tv1 import data as D
from tv1 import split as SP
from tv1.model import Model
from tv1.train import DEV, cache_dim, make_center, project
from tv2.family import run_dir

OUT = D.REPO / "tailor_v2" / "analysis"


def load_model(run: str, seed_file: str = "seed0.pt"):
    """Rebuild the model of a tv2 run (towers + centres) from its saved state."""
    d = run_dir(run)
    ck = torch.load(d / "models" / seed_file, map_location=DEV, weights_only=False)
    cfg = ck["cfg"]
    fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
    keep_f, keep_v = np.ones(len(fbank.rows), bool), np.ones(len(vbank.rows), bool)
    centers = (make_center(cfg["face"], fbank, keep_f, n=1000), make_center(cfg["voice"], vbank, keep_v, n=1000,
                                                                                      nap_k=int((cfg["model"].get("nap") or {}).get("k", 0))))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(ck["id_index"]), {**cfg["model"], "w_cls": 0.0}, centers).to(DEV)
    model.load_state_dict(ck["state"])
    model.eval()
    return cfg, model, fbank, vbank


def cell_eers(trials, s) -> dict[str, float]:
    out = {c: 100 * eer(trials.label[trials.cell == c], s[trials.cell == c]) for c in np.unique(trials.cell)}
    out["cv_overall"] = float(np.mean([out[c] for c in SP.CV_CELLS if c in out]))
    return out


def headroom(run: str) -> pd.DataFrame:
    cfg, model, fbank, vbank = load_model(run)
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    fz = dict(zip(fi, project(model.face, fbank.x[fi])))
    vz = dict(zip(vi, project(model.voice, vbank.x[vi])))
    fid, vid = fbank.rows.identity.to_numpy(), vbank.rows.identity.to_numpy()

    def means(rows_id, held_rows, bank, tower):
        """Per held-out identity: mean projected embedding over ALL its rows (cleaner input), L2."""
        idx = np.flatnonzero(np.isin(rows_id, list(held)))
        z = project(tower, bank.x[idx])
        df = pd.DataFrame(z).groupby(rows_id[idx]).mean()
        m = df.to_numpy()
        return dict(zip(df.index, m / np.linalg.norm(m, axis=1, keepdims=True)))

    mf, mv = means(fid, held, fbank, model.face), means(vid, held, vbank, model.voice)
    F = np.stack([fz[r] for r in trials.face])
    V = np.stack([vz[r] for r in trials.voice])
    MF = np.stack([mf[fid[r]] for r in trials.face])
    MV = np.stack([mv[vid[r]] for r in trials.voice])
    rows = {"sample face, sample voice": cell_eers(trials, (F * V).sum(1)),
            "mean face, sample voice": cell_eers(trials, (MF * V).sum(1)),
            "sample face, mean voice": cell_eers(trials, (F * MV).sum(1)),
            "mean face, mean voice": cell_eers(trials, (MF * MV).sum(1))}
    t = pd.DataFrame(rows).T.round(2)
    write("headroom_" + run, t, f"Headroom ({run}, seed 0, raw cosine, no score cues). Per-identity means use all rows of "
                                "the held-out identity, so this is an upper bound on what cleaner single-modality inputs give.")
    return t


def age_of(mod: str, df: pd.DataFrame) -> pd.Series:
    """Predicted age per row (MiVOLO for faces, audeering for voices), indexed like df."""
    from tv1.attrs import attr

    return pd.Series(attr(mod, "age", df.source.to_numpy(), df.sha1.to_numpy()), index=df.index)


def probes(n: int = 40000, only: list[str] | None = None, sources: list[str] | None = None) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression, Ridge

    from tv1.data import identity_gender

    held = SP.holdout_ids(0)
    sex = identity_gender()
    # cross-modal age target: mean MiVOLO face age per identity (for voices: not circular for audeering embeddings)
    frt = D.rows_table("face")
    frt = frt[~frt.aug].sample(frac=1, random_state=0).groupby("identity").head(30)
    face_age_id = age_of("face", frt).groupby(frt.identity).mean()
    out = []
    for mod, encs in (("face", ["facenet", "arcface_r100", "vggface_fc7", "clip_vitl14", "clip_vith14", "farl_b16",
                                "senet50_vggface2", "siglip2_so400m", "dinov2_vitl14", "adaface_ir101"]),
                      ("voice", ["wespeaker_r293", "wespeaker_r34", "ecapa_sb", "ecapa_org", "wavlm_sv",
                                 "aud6_hidden", "aud24_hidden", "aud24_l12"])):
        encs = [e for e in encs if only is None or e in only]
        if not encs:
            continue
        rt = D.rows_table(mod)
        rt = rt[~rt.aug]
        if sources:
            rt = rt[rt.source.isin(sources)]
        rng = np.random.default_rng(0)
        tr = rt[~rt.identity.isin(held)].sample(n=min(n, len(rt)), random_state=0)
        te = rt[rt.identity.isin(held)]
        te = te.sample(n=min(n // 4, len(te)), random_state=0)
        age_tr, age_te = age_of(mod, tr), age_of(mod, te)
        for e in encs:
            Xtr = np.concatenate([D.gather(s, e, g.sha1.to_numpy()) for s, g in tr.groupby("source", sort=False)])
            ytr_id = np.concatenate([g.identity.to_numpy() for _, g in tr.groupby("source", sort=False)])
            ytr_sex = (sex.reindex(ytr_id) == "m").to_numpy()
            atr = np.concatenate([age_tr.reindex(g.index).to_numpy() for _, g in tr.groupby("source", sort=False)])
            Xte = np.concatenate([D.gather(s, e, g.sha1.to_numpy()) for s, g in te.groupby("source", sort=False)])
            yte_id = np.concatenate([g.identity.to_numpy() for _, g in te.groupby("source", sort=False)])
            yte_sex = (sex.reindex(yte_id) == "m").to_numpy()
            ate = np.concatenate([age_te.reindex(g.index).to_numpy() for _, g in te.groupby("source", sort=False)])
            g_acc = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr_sex).score(Xte, yte_sex)
            ok_tr, ok_te = ~np.isnan(atr), ~np.isnan(ate)
            pa = Ridge(alpha=10.0).fit(Xtr[ok_tr], atr[ok_tr]).predict(Xte[ok_te])
            age_mae = float(np.mean(np.abs(pa - ate[ok_te])))
            age_r = float(np.corrcoef(pa, ate[ok_te])[0, 1])
            ftr, fte = face_age_id.reindex(ytr_id).to_numpy(), face_age_id.reindex(yte_id).to_numpy()
            mtr, mte = ~np.isnan(ftr), ~np.isnan(fte)
            pf = Ridge(alpha=10.0).fit(Xtr[mtr], ftr[mtr]).predict(Xte[mte])
            fage_r = float(np.corrcoef(pf, fte[mte])[0, 1])
            # within-modality identity verification on held-out rows: 20k random pairs + 20k same-identity pairs
            a = rng.integers(0, len(Xte), 20000)
            b = rng.integers(0, len(Xte), 20000)
            same = pd.Series(np.arange(len(yte_id))).groupby(yte_id).apply(list)
            pa_, pb_ = [], []
            for lst in same:
                if len(lst) > 1:
                    for _ in range(min(20, len(lst))):
                        i, j = rng.choice(lst, 2, replace=False)
                        pa_.append(i)
                        pb_.append(j)
            A, B = np.r_[a, pa_], np.r_[b, pb_]
            lab = yte_id[A] == yte_id[B]
            Xn = Xte / np.linalg.norm(Xte, axis=1, keepdims=True)
            id_eer = 100 * eer(lab, (Xn[A] * Xn[B]).sum(1))
            out.append({"modality": mod, "encoder": e, "dim": cache_dim(e), "gender acc %": round(100 * g_acc, 1),
                        "age MAE (y)": round(age_mae, 1), "age r": round(age_r, 3), "id face-age r": round(fage_r, 3), "identity EER %": round(id_eer, 1)})
            print(out[-1], flush=True)
    t = pd.DataFrame(out)
    write("probes" + ("_" + "_".join(only) if only else ""), t, "Linear probes on frozen embeddings: trained on training-identity rows, scored on held-out "
                       "identities (CV v3). Age targets: MiVOLO face age / audeering voice age (predicted, not true age).")
    return t


def errors(run: str) -> pd.DataFrame:
    from tv1.attrs import age_agreement, age_calibration

    d = run_dir(run)
    cfg = __import__("yaml").safe_load((d / "config.yaml").read_text())
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    s = np.load(d / "cv_sim.npy")
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    gap = -10 * age_agreement(fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
                              vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice], age_calibration(held))
    rows = []
    for c in [c for c in np.unique(trials.cell) if c.endswith("/gender")]:
        m = trials.cell == c
        neg = m & (trials.label == 0)
        pos = m & (trials.label == 1)
        thr = np.sort(s[pos])[int(len(s[pos]) * 0.25)]  # negatives scoring above the 25th pct of positives = hard
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 100)):
            b = neg & (gap >= lo) & (gap < hi)
            rows.append({"cell": c, "age gap (y)": f"{lo}-{hi}", "negatives": int(b.sum()),
                         "share above pos q25 %": round(100 * float((s[b] > thr).mean()), 1) if b.any() else math.nan})
    t = pd.DataFrame(rows)
    write("errors_" + run, t, f"Gender-cell CV negatives of {run} by face-voice predicted age gap: share scoring above the "
                              "25th percentile of positives (higher = harder).")
    return t


def write(name: str, t: pd.DataFrame, note: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text(f"# {name}\n\n{note}\n\n{t.to_markdown()}\n")
    print(t.to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["headroom", "probes", "errors"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--encoders", help="comma list: probe only these")
    ap.add_argument("--sources", help="comma list: rows from these sources only")
    a = ap.parse_args()
    {"headroom": lambda: headroom(a.run), "probes": lambda: probes(a.n, a.encoders and a.encoders.split(","), a.sources and a.sources.split(",")), "errors": lambda: errors(a.run)}[a.kind]()


if __name__ == "__main__":
    main()
