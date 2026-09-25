"""Tier A steps: they use the SET of unique faces / voices of the list being scored (unlabelled).

Gated by `flag.config.TRANSDUCTIVE_TIER_A` (checked by the pipeline before any step runs).
None of them looks at which face is paired with which voice (that would be Tier B, forbidden).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from flag.scoring.context import ScoreContext, View, base_matrix, l2n
from flag.scoring.steps import topk_stats, topk_stats_loo

MODALITIES = ("face", "voice")


def _shrunk_cov(x: np.ndarray, shrinkage: float) -> np.ndarray:
    c = np.cov(x, rowvar=False)
    c = np.atleast_2d(c)
    target = np.trace(c) / c.shape[0]
    return (1.0 - shrinkage) * c + shrinkage * target * np.eye(c.shape[0])


def _sym_power(c: np.ndarray, p: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(c)
    vals = np.clip(vals, 1e-8, None)
    return (vecs * vals**p) @ vecs.T


def _list_transform(ctx: ScoreContext, modality: str, whiten: bool, shrinkage: float):
    ids = ctx.view.face_ids if modality == "face" else ctx.view.voice_ids
    x = ctx.head.inputs(modality, ids).astype(np.float64)
    mu = x.mean(0)
    if not whiten or len(ids) < 2:
        return lambda z: z - mu
    x_train = ctx.head.inputs(modality, ctx.train_files(modality)[0]).astype(np.float64)
    a = _sym_power(_shrunk_cov(x, shrinkage), -0.5) @ _sym_power(
        _shrunk_cov(x_train, shrinkage), 0.5
    )
    return lambda z: (z - mu) @ a


def per_list_whiten(
    ctx: ScoreContext,
    modalities: tuple[str, ...] | list[str] = MODALITIES,
    whiten: bool = False,
    shrinkage: float = 0.1,
) -> ScoreContext:
    """Centre the standardised tower INPUTS on the list's unique files, then re-embed.

    whiten=True: also whiten with the shrunk list covariance and recolour with the shrunk training
    covariance (CORAL style), so the tower sees training-like second-order statistics.
    """
    bad = set(modalities) - set(MODALITIES)
    if bad:
        raise ValueError(f"per_list_whiten: unknown modalities {sorted(bad)}")
    head = ctx.head
    transforms = {m: _list_transform(ctx, m, whiten, shrinkage) for m in modalities}
    prev = ctx.embed_fn

    def embed_fn(modality: str, sha1s: np.ndarray) -> np.ndarray:
        if modality not in transforms:
            return prev(modality, sha1s)
        x = transforms[modality](head.inputs(modality, sha1s).astype(np.float64))
        return head.embed_inputs(modality, x.astype(np.float32))

    v = ctx.view
    view = replace(
        v, face_emb=embed_fn("face", v.face_ids), voice_emb=embed_fn("voice", v.voice_ids)
    )
    return replace(ctx, embed_fn=embed_fn, view=view)


def _smooth(e: np.ndarray, k: int, tau: float) -> np.ndarray:
    n = len(e)
    k = min(int(k), n - 1)
    if k < 1:
        return e
    s = e @ e.T
    np.fill_diagonal(s, -np.inf)
    nbr = np.argsort(s, axis=1, kind="stable")[:, ::-1][:, :k]
    rows = np.arange(n)[:, None]
    w = np.zeros_like(s)
    w[rows, nbr] = s[rows, nbr]
    w[w <= tau] = 0.0
    return l2n(e + w @ e)


def neighbour_smoothing(
    ctx: ScoreContext,
    k: int = 5,
    tau: float = 0.5,
    modalities: tuple[str, ...] | list[str] = MODALITIES,
) -> ScoreContext:
    """Each list embedding -> similarity-weighted mean of itself and its top-k same-modality
    neighbours in the list with similarity > tau (self weight 1), re-normalised."""
    v = ctx.view
    face = _smooth(v.face_emb, k, tau) if "face" in modalities else v.face_emb
    voice = _smooth(v.voice_emb, k, tau) if "voice" in modalities else v.voice_emb
    return replace(ctx, view=replace(v, face_emb=face, voice_emb=voice))


def as_norm_list_cohort(ctx: ScoreContext, view: View, k: int = 30) -> np.ndarray:
    """Adaptive S-norm; cohort = the list's unique files of the OTHER modality.

    On the list view the trial partner itself is left out of each side's cohort.
    """
    lst = ctx.view
    face_coh = base_matrix(ctx.base, view.face_emb, lst.voice_emb)  # faces vs list voices
    voice_coh = base_matrix(ctx.base, view.voice_emb, lst.face_emb)  # voices vs list faces
    m = view.M
    if view.is_list:
        if face_coh.shape[1] < 2 or voice_coh.shape[1] < 2:
            return m
        mf, sf = topk_stats_loo(face_coh, k)  # (n_f, n_v)
        mv, sv = topk_stats_loo(voice_coh, k)  # (n_v, n_f)
        return 0.5 * ((m - mf) / sf + (m - mv.T) / sv.T)
    mf, sf = topk_stats(face_coh, k)
    mv, sv = topk_stats(voice_coh, k)
    return 0.5 * ((m - mf[:, None]) / sf[:, None] + (m - mv[None, :]) / sv[None, :])
