"""Labelled MIRROR list sets with the dev structure: the bench on which every ground-v0 method is tuned.

Identities: the bilingual MAV-Celeb identities in the CV holdout (mavv1 12 English/Urdu, mavv2 16 English/Hindi, mavv3
10 English/German), unseen by the holdout tower models (common.TOWER_RUNS). Each seed draws 30 of them (dev has 30).
"English" lists use English-video voices and faces, "Bangla" lists the other language (the unheard stand-in).
Copied from dev (structure only, no labels): pairs per list, 50% positives (estimator README), gender lists with
same-gender negatives, the per-list voice and face reuse histograms, voices shared by the two lists of a language
(English 206, Bangla 273). Identity weights are log-normal (sigma 0.5), as dev's per-identity counts are unknown.

python -m ground_v0.mirror            # writes OUT/mirror_s{0..4}.parquet
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ground_v0.common import CELLS, OUT
from tv1 import data as D
from tv1 import split as SP

SOURCES = ("mavv1", "mavv2", "mavv3")
N_IDS = 30
SEEDS = range(5)
SHARED_VOICES = {"English": 206, "Bangla": 273}
FACES_PER_VIDEO = 25


def dev_shape() -> dict:
    d = D.dev_pairs()
    out = {}
    for (t, lang), g in d.groupby(["track", "lang"]):
        out[(t, lang)] = {"n": len(g), "vh": g.voice_sha1.value_counts().value_counts().sort_index().to_dict(),
                          "fh": g.face_sha1.value_counts().value_counts().sort_index().to_dict()}
    return out


def pools() -> tuple[pd.DataFrame, pd.DataFrame]:
    held = SP.holdout_ids(0)
    f, v = [], []
    for s in SOURCES:
        for m, acc in (("face", f), ("voice", v)):
            df = pd.read_parquet(D.FEAT / s / f"items_{m}.parquet", columns=["sha1", "identity", "lang_folder", "video"])
            df = df[df.identity.isin(held)].drop_duplicates("sha1")
            df["lang"] = np.where(df.lang_folder == "English", "English", "Bangla")
            df["src"] = s
            acc.append(df)
    return pd.concat(f, ignore_index=True), pd.concat(v, ignore_index=True)


def multiplicities(hist: dict, rng) -> np.ndarray:
    m = np.concatenate([np.full(c, k) for k, c in hist.items()])
    return rng.permutation(m)


def build(seed: int, shape: dict, fpool: pd.DataFrame, vpool: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gender = D.identity_gender()
    ok = sorted(set(fpool.identity) & set(vpool[vpool.lang == "English"].identity) & set(vpool[vpool.lang == "Bangla"].identity))
    ids = rng.choice(ok, size=N_IDS, replace=False)
    w = pd.Series(rng.lognormal(0, 0.5, N_IDS), index=ids)
    sex = gender.reindex(ids)
    # faces: at most FACES_PER_VIDEO frames per video, then split per (identity, language) over the two lists
    fp = fpool[fpool.identity.isin(ids)].sample(frac=1, random_state=seed)
    fp = fp.groupby(["identity", "video"]).head(FACES_PER_VIDEO)
    rows = []
    for lang in ("English", "Bangla"):
        lists = [(t, lang) for t, l2 in CELLS if l2 == lang]
        vh = {k: multiplicities(shape[k]["vh"], rng) for k in lists}
        n_unique = {k: len(vh[k]) for k in lists}
        n_union = sum(n_unique.values()) - SHARED_VOICES[lang]
        vp = vpool[vpool.identity.isin(ids) & (vpool.lang == lang)]
        # voices per identity ~ weights, capped by what exists
        cnt = rng.multinomial(n_union, (w / w.sum()).to_numpy())
        have = vp.identity.value_counts().reindex(ids).fillna(0).astype(int).to_numpy()
        cnt = np.minimum(cnt, have)
        while cnt.sum() < n_union and (have > cnt).any():  # redistribute the overflow
            free = np.flatnonzero(have > cnt)
            cnt[rng.choice(free)] += 1
        union = pd.concat([vp[vp.identity == i].sample(n=int(c), random_state=seed) for i, c in zip(ids, cnt) if c])
        union = union.sample(frac=1, random_state=seed + 1)
        shared = min(SHARED_VOICES[lang], len(union) - max(n_unique.values()))
        a, b = lists
        ua = n_unique[a]
        sets = {a: union.iloc[:ua], b: pd.concat([union.iloc[:shared], union.iloc[ua: ua + n_unique[b] - shared]])}
        for k in lists:
            vs = sets[k]
            mult = vh[k][: len(vs)]
            slots = vs.loc[vs.index.repeat(mult)].sample(frac=1, random_state=seed + 2)
            n = len(slots)
            label = rng.permutation(np.r_[np.ones(n // 2, int), np.zeros(n - n // 2, int)])
            fl = fp[fp.lang == lang]
            if fl.identity.nunique() < N_IDS:  # an identity without faces in this language: use all its faces
                fl = fp
            fby = {i: list(g.sha1) for i, g in fl.groupby("identity")}
            fsrc = dict(zip(fp.sha1, fp.src))
            used: dict[str, list[str]] = {}
            n_repeat = n - sum(shape[k]["fh"].values())
            repeat = set(rng.choice(n, size=max(n_repeat, 0), replace=False).tolist())
            for j, (vrow, lab) in enumerate(zip(slots.itertuples(), label)):
                vi = vrow.identity
                if lab:
                    fi = vi
                else:
                    cand = [i for i in ids if i != vi and (k[0] == "no_gender" or sex[i] == sex[vi])]
                    fi = cand[rng.integers(len(cand))]
                pool = fby[fi]
                if (j in repeat and used.get(fi)) or not pool:  # a planned repeat, or the identity's faces ran out
                    fsha = used[fi][rng.integers(len(used[fi]))]
                else:
                    fsha = pool.pop()  # fby lists are shuffled (fp was), so pop draws without replacement
                    used.setdefault(fi, []).append(fsha)
                rows.append((f"m{seed}_{k[0]}_{k[1]}_{j:05d}", k[0], k[1], j, fsrc[fsha], fsha, fi,
                             vrow.src, vrow.sha1, vi, lab))
    return pd.DataFrame(rows, columns=["pair_id", "track", "lang", "row_in_list", "face_src", "face_sha1", "face_id",
                                       "voice_src", "voice_sha1", "voice_id", "label"])


def load(seed: int) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"mirror_s{seed}.parquet")


def main() -> None:
    shape = dev_shape()
    fpool, vpool = pools()
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        ls = build(seed, shape, fpool, vpool)
        ls.to_parquet(OUT / f"mirror_s{seed}.parquet", index=False)
        g = ls.groupby(["track", "lang"])
        print(f"seed {seed}: " + "; ".join(
            f"{t}/{lang} n={len(x)} pos={x.label.mean():.2f} faces={x.face_sha1.nunique()} voices={x.voice_sha1.nunique()}"
            for (t, lang), x in g) + f"; ids {ls.voice_id.nunique()}", flush=True)


if __name__ == "__main__":
    main()
