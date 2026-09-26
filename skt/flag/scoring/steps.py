"""Scoring steps that use training statistics only (always allowed).

Step kinds:
    embed  fn(ctx, **params) -> ScoreContext        changes embeddings (before the base score)
    base   fn(ctx, view) -> M                        base score matrix from embeddings
    post   fn(ctx, view, **params) -> M              transforms the current score matrix of a view

Post steps are written against a generic view so the same transform can be replayed on a
training reference view (used by `per_gender_znorm(stats="train")`).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from sklearn.linear_model import LogisticRegression

from flag.scoring.context import ScoreContext, View, base_matrix, l2n

MIN_STD = 1e-6
TRAIN_REF_FILES = 400  # unique train faces / voices in the reference view
TRAIN_REF_SEED = 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def topk_stats(c: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of the k largest values of each row of c."""
    k = int(max(1, min(k, c.shape[1])))
    top = np.sort(c, axis=1)[:, c.shape[1] - k :]
    return top.mean(1), np.maximum(top.std(1), MIN_STD)


def topk_stats_loo(c: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k mean/std of row i excluding column j, for every entry (i, j) of c."""
    m = c.shape[1]
    k = int(max(1, min(k, m - 1)))
    top = np.sort(c, axis=1)[:, ::-1][:, : k + 1]  # descending, k + 1 values
    s_k, q_k = top[:, :k].sum(1), (top[:, :k] ** 2).sum(1)
    s_all, q_all = top.sum(1), (top**2).sum(1)
    in_top = c >= top[:, [k]]
    s = np.where(in_top, s_all[:, None] - c, s_k[:, None])
    q = np.where(in_top, q_all[:, None] - c**2, q_k[:, None])
    mean = s / k
    std = np.sqrt(np.clip(q / k - mean**2, 0.0, None))
    return mean, np.maximum(std, MIN_STD)


def identity_centroids(ctx: ScoreContext, modality: str) -> np.ndarray:
    key = ("centroids", modality, id(ctx.embed_fn))
    if key not in ctx.memo:
        emb, ident = ctx.train_embed(modality)
        codes, uniq = _factorize(ident)
        sums = np.zeros((len(uniq), emb.shape[1]))
        np.add.at(sums, codes, emb)
        ctx.memo[key] = l2n(sums)
    return ctx.memo[key]


def _factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, codes = np.unique(values, return_inverse=True)
    return codes, uniq


def face_gender_groups(p_male: np.ndarray, hi: float, lo: float) -> np.ndarray:
    return np.where(p_male > hi, "m", np.where(p_male < lo, "f", "u"))


# ---------------------------------------------------------------------------
# base scores
# ---------------------------------------------------------------------------


def cosine(ctx: ScoreContext, view: View) -> np.ndarray:
    return base_matrix("cosine", view.face_emb, view.voice_emb)


def neg_l2(ctx: ScoreContext, view: View) -> np.ndarray:
    return base_matrix("neg_l2", view.face_emb, view.voice_emb)


# ---------------------------------------------------------------------------
# embedding steps (train statistics)
# ---------------------------------------------------------------------------


def remove_gender_direction(
    ctx: ScoreContext, C: float = 1.0, only_gender_lists: bool = False
) -> ScoreContext:
    """Project the direction of a linear gender probe (fit on train joint embeddings) out.

    only_gender_lists: apply only on gender-constrained lists. On standard lists gender is
    legitimate evidence; the P07 ablation showed removing it there costs about 2 points Std-En.
    The track is list metadata (which file the list came from), not a label.
    """
    if only_gender_lists and not ctx.is_gender_list:
        return ctx
    gender = ctx.train_rows.drop_duplicates("identity").set_index("identity").gender
    ef, idf = ctx.train_embed("face")
    ev, idv = ctx.train_embed("voice")
    x = np.vstack([ef, ev])
    y = (gender.reindex(np.concatenate([idf, idv])).to_numpy() == "m").astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("remove_gender_direction needs both genders in the training rows")
    probe = LogisticRegression(C=C, max_iter=2000).fit(x, y)
    w = l2n(probe.coef_.astype(np.float64))[0]

    def project(e: np.ndarray) -> np.ndarray:
        e = np.asarray(e, dtype=np.float64)
        return l2n(e - np.outer(e @ w, w))

    prev = ctx.embed_fn

    def embed_fn(modality: str, sha1s: np.ndarray) -> np.ndarray:
        return project(prev(modality, sha1s))

    v = ctx.view
    view = replace(v, face_emb=project(v.face_emb), voice_emb=project(v.voice_emb))
    return replace(ctx, embed_fn=embed_fn, view=view)


# ---------------------------------------------------------------------------
# post steps (train statistics)
# ---------------------------------------------------------------------------


def as_norm_train_cohort(ctx: ScoreContext, view: View, k: int = 30) -> np.ndarray:
    """Adaptive S-norm; cohort = training identity centroids of the OTHER modality."""
    face_coh = base_matrix(ctx.base, view.face_emb, identity_centroids(ctx, "voice"))
    voice_coh = base_matrix(ctx.base, view.voice_emb, identity_centroids(ctx, "face"))
    mf, sf = topk_stats(face_coh, k)
    mv, sv = topk_stats(voice_coh, k)
    m = view.M
    return 0.5 * ((m - mf[:, None]) / sf[:, None] + (m - mv[None, :]) / sv[None, :])


def gender_mismatch_penalty(ctx: ScoreContext, view: View, w: float = 0.2) -> np.ndarray:
    """s - w * |P(male | face) - P(male | voice)|; no-op on gender lists."""
    if ctx.is_gender_list:
        return view.M
    pf = ctx.attr("face", view.face_ids)
    pv = ctx.attr("voice", view.voice_ids)
    return view.M - w * np.abs(pf[:, None] - pv[None, :])


def _train_reference_view(ctx: ScoreContext) -> View:
    """Sampled train faces x train voices, scored by the base step and every earlier post step."""
    from flag.scoring.registry import REGISTRY  # late import: registry imports this module

    rng = np.random.default_rng(TRAIN_REF_SEED)
    ids = {}
    for modality in ("face", "voice"):
        files, _ = ctx.train_files(modality)
        n = min(TRAIN_REF_FILES, len(files))
        ids[modality] = np.sort(rng.choice(files, n, replace=False))
    view = View(
        ids["face"],
        ids["voice"],
        ctx.embed_fn("face", ids["face"]),
        ctx.embed_fn("voice", ids["voice"]),
    )
    view = replace(view, M=REGISTRY[ctx.base].fn(ctx, view))
    for call in ctx.history:
        view = replace(view, M=REGISTRY[call.name].fn(call.ctx, view, **call.params))
    return view


def per_gender_znorm(
    ctx: ScoreContext, view: View, hi: float = 0.9, lo: float = 0.1, stats: str = "train"
) -> np.ndarray:
    """Z-normalise the scores of each confident face-gender subgroup (m, f, uncertain).

    stats="train": subgroup mean/std from a training reference view (always allowed).
    stats="list":  from the list's own unique faces x unique voices (Tier A).
    Stats never come from the trials themselves, which would depend on the pairing (Tier B).
    """
    if stats == "list":
        ref = ctx.view
    elif stats == "train":
        ref = _train_reference_view(ctx)
    else:
        raise ValueError(f"per_gender_znorm: stats must be 'train' or 'list', got {stats!r}")
    ref_groups = face_gender_groups(ctx.attr("face", ref.face_ids), hi, lo)
    groups = face_gender_groups(ctx.attr("face", view.face_ids), hi, lo)
    out = np.empty_like(view.M, dtype=np.float64)
    for g in ("m", "f", "u"):
        rows = groups == g
        if not rows.any():
            continue
        sample = ref.M[ref_groups == g]
        if sample.size < 2:
            sample = ref.M
        out[rows] = (view.M[rows] - sample.mean()) / max(float(sample.std()), MIN_STD)
    return out
