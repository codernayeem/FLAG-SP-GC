"""Cheap signal statistics per file (no model forward pass): recording channel, pitch, image colour/background.

Same deterministic function for every file (train and dev); output rows follow manifest order.
python handcrafted.py  ->  feats/hc_{img,aud}_{split}.npy
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

import lib

DS = lib.REPO / "dataset"
OUT = Path(__file__).with_name("feats")
SR = 16000
NFFT, HOP = 512, 160


def _mel_fb(n_mels=40, fmin=50, fmax=8000):
    m = lambda f: 2595 * np.log10(1 + f / 700)
    im = lambda x: 700 * (10 ** (x / 2595) - 1)
    pts = im(np.linspace(m(fmin), m(fmax), n_mels + 2))
    bins = np.floor((NFFT + 1) * pts / SR).astype(int)
    fb = np.zeros((n_mels, NFFT // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        fb[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        fb[i, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return fb


FB = _mel_fb()
FREQS = np.fft.rfftfreq(NFFT, 1 / SR)


def audio_feats(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    x = x[: SR * 30]  # first 30 s is plenty for channel statistics
    n = 1 + max(0, (len(x) - NFFT) // HOP)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[np.minimum(idx, len(x) - 1)] * np.hanning(NFFT)[None]
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-10
    e_db = 10 * np.log10(P.sum(1))
    lm = np.log(P @ FB.T + 1e-10)
    loud = e_db > np.percentile(e_db, 50)
    quiet = e_db <= np.percentile(e_db, 20)
    lm_s, lm_q = lm[loud].mean(0), lm[quiet].mean(0)  # speech EQ and noise-floor EQ
    lm_std = lm[loud].std(0)
    cum = np.cumsum(P[loud], 1) / P[loud].sum(1, keepdims=True)
    roll95 = FREQS[(cum < 0.95).sum(1).clip(max=len(FREQS) - 1)]
    roll99 = FREQS[(cum < 0.99).sum(1).clip(max=len(FREQS) - 1)]
    cent = (P[loud] * FREQS).sum(1) / P[loud].sum(1)
    # pitch: autocorrelation on loud frames, 60-400 Hz
    lo, hi = SR // 400, SR // 60
    f0 = []
    for f in fr[loud][:: 2]:
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, 2 * NFFT)) ** 2)[: hi + 1]
        if ac[0] <= 0:
            continue
        k = lo + np.argmax(ac[lo:hi + 1])
        if ac[k] / ac[0] > 0.35:
            f0.append(SR / k)
    f0 = np.array(f0) if len(f0) > 3 else np.array([np.nan] * 4)
    lf0 = np.log(f0)
    stats = [len(x) / SR, np.percentile(e_db, 5), np.percentile(e_db, 50), np.percentile(e_db, 95),
             np.percentile(e_db, 95) - np.percentile(e_db, 5), np.median(roll95), np.median(roll99),
             cent.mean(), np.nanmedian(lf0), np.nanpercentile(lf0, 25), np.nanpercentile(lf0, 75),
             np.nanstd(lf0), np.isfinite(f0).mean() * len(f0) / max(loud.sum() / 2, 1)]
    return np.concatenate([lm_s, lm_q, lm_std, np.nan_to_num(np.array(stats), nan=0.0)]).astype(np.float32)


def image_feats(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((224, 224))
    a = np.asarray(im, np.float32) / 255.0
    lab = np.asarray(im.convert("YCbCr"), np.float32) / 255.0
    thumb = np.asarray(im.resize((6, 6), Image.BILINEAR), np.float32).reshape(-1) / 255.0
    border = np.concatenate([lab[:24].reshape(-1, 3), lab[-24:].reshape(-1, 3),
                             lab[:, :24].reshape(-1, 3), lab[:, -24:].reshape(-1, 3)])
    centre = lab[56:168, 56:168].reshape(-1, 3)
    g = lab[..., 0]
    lap = (np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])).mean()
    hist = np.histogramdd(lab.reshape(-1, 3), bins=(4, 4, 4), range=[(0, 1)] * 3)[0].reshape(-1)
    hist = hist / hist.sum()
    stats = np.concatenate([border.mean(0), border.std(0), centre.mean(0), centre.std(0),
                            [lap, Path(path).stat().st_size / 1e4, g.std()]])
    return np.concatenate([thumb, np.sqrt(hist), stats]).astype(np.float32)


def rows():
    out = {"train_real": [(DS / "train_set/train_set" / r.voice, DS / "train_set/train_set" / r.face)
                          for r in lib.manifest("train_English").itertuples()]}
    for name, stem, _ in lib.LISTS:
        track = "gender" if stem.startswith("dev_gender") else "no_gender"
        out[stem] = [(DS / "dev_set" / track / r.voice, DS / "dev_set" / track / r.face)
                     for r in lib.manifest(stem).itertuples()]
    return out


def _both(vf):
    return audio_feats(str(vf[0])), image_feats(str(vf[1]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for split, lst in rows().items():
        if (OUT / f"hc_aud_{split}.npy").exists():
            continue
        # dedupe identical paths (train reuses voices)
        uniq = sorted(set(lst))
        with Pool(4) as p:
            res = dict(zip(uniq, p.map(_both, uniq, chunksize=16)))
        A = np.stack([res[k][0] for k in lst])
        I = np.stack([res[k][1] for k in lst])
        np.save(OUT / f"hc_aud_{split}.npy", A)
        np.save(OUT / f"hc_img_{split}.npy", I)
        print(split, A.shape, I.shape, flush=True)
