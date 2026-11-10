"""tailor_v12 step 2 gate (2026-11-10): does recording condition link a face frame to its own speech segment?
Design fixed in tailor_v12/NOTES.md step 2 before any result. FLAG train list only (no dev, no CV data), CPU.

.venv/bin/python tailor_v12/chan_gate.py   -> tailor_v12/runs/chan_gate.csv, chan_feats.parquet
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "tailor_data/raw/challenge/data/train_set/train_set"
OUT = REPO / "tailor_v12" / "runs"
GENDER = REPO / "dataset" / "meta_file_train_set.csv"
NB = 24  # linear bands of 333 Hz up to 8 kHz


def audio_feats(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == 16000, sr
    clip = float(np.mean(np.abs(x) > 0.99))
    n, h = 400, 160
    nf = max(1, 1 + (len(x) - n) // h)
    idx = np.arange(n)[None, :] + h * np.arange(nf)[:, None]
    fr = x[np.minimum(idx, len(x) - 1)] * np.hanning(n)[None, :]
    p = np.abs(np.fft.rfft(fr, 512, axis=1)) ** 2 + 1e-10  # nf x 257
    e = 10 * np.log10(p.sum(1))
    edges = np.linspace(0, 257, NB + 1).astype(int)
    bands = np.stack([p[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    bdb = 10 * np.log10(bands)
    loud = e >= np.percentile(e, 50)
    quiet = e <= np.percentile(e, 20)
    lt_all = 10 * np.log10(bands.mean(0))
    lt_q = 10 * np.log10(bands[quiet].mean(0))
    p10, p50, p90 = np.percentile(e, [10, 50, 90])
    hi4 = 10 * np.log10(p[loud][:, 128:].sum() / p[loud][:, :128].sum())
    hi7 = 10 * np.log10(p[loud][:, 224:].sum() / p[loud][:, :224].sum())
    flat = np.exp(np.mean(np.log(p), 1)) / p.mean(1)
    return np.concatenate([[p10, p50, p90, p90 - p10, hi4, hi7, np.median(flat[quiet]), np.median(flat[loud]), clip,
                            float(np.mean(x)), float(np.std(bdb[loud][:, 3:12].mean(1)))],
                           lt_all - lt_all.mean(), lt_q - lt_q.mean()]).astype(np.float64)


def face_feats(path: str) -> np.ndarray:
    im = Image.open(path)
    q = float(sum(im.quantization[0])) if getattr(im, "quantization", None) else np.nan
    a = np.asarray(im.convert("RGB"), np.float64) / 255.0
    g = a @ np.array([0.299, 0.587, 0.114])
    hsv = np.asarray(im.convert("HSV"), np.float64) / 255.0
    b = 20
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    c = g[56:168, 56:168]
    lapc = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:] - 4 * c[1:-1, 1:-1]
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8].mean() / (dx.mean() + 1e-9)
    by = dy[7::8, :].mean() / (dy.mean() + 1e-9)
    box = (g[:-2, :-2] + g[:-2, 1:-1] + g[:-2, 2:] + g[1:-1, :-2] + g[1:-1, 1:-1] + g[1:-1, 2:] + g[2:, :-2]
           + g[2:, 1:-1] + g[2:, 2:]) / 9
    noise = np.median(np.abs(g[1:-1, 1:-1] - box))
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    yy, xx = np.mgrid[-112:112, -112:112]
    r = np.sqrt(xx ** 2 + yy ** 2) / 112
    hf = F[r > 0.5].sum() / F.sum()
    return np.array([*a.reshape(-1, 3).mean(0), *a.reshape(-1, 3).std(0), hsv[..., 1].mean(), hsv[..., 2].mean(),
                     hsv[..., 2].std(), *border.mean(0), border.std(), np.log(lap.var() + 1e-9), np.log(lapc.var() + 1e-9),
                     bx, by, np.log(noise + 1e-6), np.log(hf + 1e-9), q], np.float64)


def eer(y, s) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(1 - tpr - fpr))
    return 100 * float((fpr[i] + 1 - tpr[i]) / 2)


def design(F, A):
    return np.hstack([F, A, (F[:, :, None] * A[:, None, :]).reshape(len(F), -1)])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(ROOT / "train_English.txt", sep=" ", header=None, names=["pid", "lab", "voice", "face", "id", "x"])
    sex = pd.read_csv(GENDER, header=None, names=["id", "g"]).set_index("id").g
    voices, faces = sorted(lst.voice.unique()), sorted(lst.face.unique())
    with ProcessPoolExecutor(24) as ex:
        A = np.stack(list(ex.map(audio_feats, [str(ROOT / v) for v in voices], chunksize=32)))
        Fm = np.stack(list(ex.map(face_feats, [str(ROOT / f) for f in faces], chunksize=32)))
    print(f"features: {len(voices)} voices x {A.shape[1]}, {len(faces)} faces x {Fm.shape[1]}; "
          f"JPEG quant sums: {np.unique(Fm[:, -1])[:8]}", flush=True)
    Fm = Fm[:, :-1] if np.unique(Fm[:, -1]).size == 1 else Fm  # constant column carries nothing
    vi = {v: i for i, v in enumerate(voices)}
    fi = {f: i for i, f in enumerate(faces)}
    lst = lst.assign(v=lst.voice.map(vi), f=lst.face.map(fi), g=lst.id.map(sex))
    ids = np.array(sorted(lst.id.unique()))
    rng = np.random.default_rng(0)
    fold = dict(zip(rng.permutation(ids), np.arange(len(ids)) % 5))
    lst["fold"] = lst.id.map(fold)
    rows, scores = [], {k: ([], []) for k in ("ng", "g", "ctrl")}
    for k in range(5):
        tr, te = lst[lst.fold != k], lst[lst.fold == k]
        # training pairs: listed positives + 4 other-identity voices per pair
        nf = np.repeat(tr.f.to_numpy(), 4)
        nid = np.repeat(tr.id.to_numpy(), 4)
        nv = tr.v.to_numpy()[rng.integers(0, len(tr), len(nf))]
        vid = pd.Series(tr.id.to_numpy(), index=tr.v.to_numpy()).groupby(level=0).first()
        keep = vid.reindex(nv).to_numpy() != nid
        f_idx = np.concatenate([tr.f.to_numpy(), nf[keep]])
        v_idx = np.concatenate([tr.v.to_numpy(), nv[keep]])
        y = np.concatenate([np.ones(len(tr)), np.zeros(keep.sum())])
        mf, sf_ = Fm[tr.f].mean(0), Fm[tr.f].std(0) + 1e-9
        ma, sa = A[tr.v].mean(0), A[tr.v].std(0) + 1e-9
        Fz, Az = (Fm - mf) / sf_, (A - ma) / sa
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(design(Fz[f_idx], Az[v_idx]), y)

        def sc(f, v):
            return clf.decision_function(design(Fz[f], Az[v]))

        # test trials on the held fold
        te = te.reset_index(drop=True)
        vid_te = pd.Series(te.id.to_numpy(), index=te.v.to_numpy()).groupby(level=0).first()
        p = sc(te.f.to_numpy(), te.v.to_numpy())
        for trk in ("ng", "g"):
            nv_ = []
            for _, r in te.iterrows():
                cand = te[(te.id != r.id) & ((te.g == r.g) if trk == "g" else True)]
                nv_.append(cand.v.to_numpy()[rng.integers(0, len(cand))])
            n = sc(te.f.to_numpy(), np.array(nv_))
            scores[trk][0].append(np.concatenate([np.ones(len(p)), np.zeros(len(n))]))
            scores[trk][1].append(np.concatenate([p, n]))
        # control: same identity, other segment (a face of another listed pair of the same id with another voice)
        cf, cp = [], []
        for i, r in te.iterrows():
            cand = te[(te.id == r.id) & (te.v != r.v)]
            if len(cand):
                cf.append(cand.f.to_numpy()[rng.integers(0, len(cand))])
                cp.append(i)
        cp = np.array(cp)
        n = sc(np.array(cf), te.v.to_numpy()[cp])
        scores["ctrl"][0].append(np.concatenate([np.ones(len(cp)), np.zeros(len(n))]))
        scores["ctrl"][1].append(np.concatenate([p[cp], n]))
        rows.append({"fold": k, "ids": te.id.nunique(), "pairs": len(te),
                     **{t: eer(scores[t][0][-1], scores[t][1][-1]) for t in scores}})
        print(rows[-1], flush=True)
    pooled = {t: eer(np.concatenate(scores[t][0]), np.concatenate(scores[t][1])) for t in scores}
    rows.append({"fold": "pooled", "ids": len(ids), "pairs": len(lst), **pooled})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "chan_gate.csv", index=False)
    print(res.round(2).to_string(index=False))
    gate = pooled["ng"] <= 40 and pooled["g"] <= 40
    print(f"GATE (pooled EER <= 40 on ng and g): {'PASS' if gate else 'FAIL'}; control same-segment vs same-identity "
          f"other segment: {pooled['ctrl']:.2f}")


if __name__ == "__main__":
    main()
