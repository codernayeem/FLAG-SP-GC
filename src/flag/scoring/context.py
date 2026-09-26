"""State passed between scoring steps.

Every step works on a *view*: the unique faces and unique voices of one set of files, their
joint-space embeddings, and the score matrix M (unique faces x unique voices). Trial scores are
gathered from M only at the very end (`ScoreContext.sims`). Because no step ever sees which face
is paired with which voice, a pair's score cannot depend on the pairing of other trials
(Tier B is excluded by construction). Tier A steps may use the SET of unique files of the list.

All scores are SIMILARITIES (higher = same person).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
import pandas as pd

from flag.features import cache

EmbedFn = Callable[[str, np.ndarray], np.ndarray]
AttrLookup = Callable[[str, np.ndarray], np.ndarray]  # (modality, sha1s) -> P(male)


class HeadLike(Protocol):
    def embed(self, modality: str, sha1s) -> np.ndarray: ...

    def inputs(self, modality: str, sha1s) -> np.ndarray: ...

    def embed_inputs(self, modality: str, x: np.ndarray) -> np.ndarray: ...


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class CacheAttrs:
    """P(male) from the feature caches: `face_attr` column 0 and `voice_attr` column 0."""

    ENCODERS = {"face": "face_attr", "voice": "voice_attr"}

    def __init__(self, root=None):
        self.root = root
        self._tables: dict[str, pd.Series] = {}

    def __call__(self, modality: str, sha1s) -> np.ndarray:
        """Column 0 of the attribute cache; '<sha1>@shift' keys read '<cache>__shift'
        (validation protocol v2) through the feature bank."""
        from flag.models.bank import block

        if self.root is not None:
            index, emb, _ = cache.read(self.ENCODERS[modality], self.root)
            table = pd.Series(emb[:, 0].astype(np.float64), index=index.sha1)
            sha1s = pd.Index(sha1s)
            if (~sha1s.isin(table.index)).any():
                raise KeyError(f"{self.ENCODERS[modality]}: files missing")
            return table.loc[sha1s].to_numpy()
        return block(self.ENCODERS[modality], sha1s)[:, 0].astype(np.float64)


@dataclass(frozen=True)
class View:
    face_ids: np.ndarray
    voice_ids: np.ndarray
    face_emb: np.ndarray
    voice_emb: np.ndarray
    M: np.ndarray | None = None  # current scores, (n_faces, n_voices)
    is_list: bool = False  # True for the trial list itself


@dataclass(frozen=True)
class StepCall:
    name: str
    params: dict
    ctx: ScoreContext  # context as it was when the step ran (for replay on other views)


@dataclass(frozen=True)
class ScoreContext:
    pairs: pd.DataFrame
    head: HeadLike
    train_rows: pd.DataFrame
    is_gender_list: bool
    attrs: AttrLookup | None
    face_inv: np.ndarray
    voice_inv: np.ndarray
    view: View
    embed_fn: EmbedFn
    base: str | None = None
    history: tuple[StepCall, ...] = ()
    memo: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def build(cls, head, train_rows, pairs, is_gender_list, attrs=None) -> ScoreContext:
        face_ids, face_inv = np.unique(pairs.face_sha1.to_numpy(), return_inverse=True)
        voice_ids, voice_inv = np.unique(pairs.voice_sha1.to_numpy(), return_inverse=True)

        def embed_fn(modality: str, sha1s: np.ndarray) -> np.ndarray:
            return head.embed(modality, sha1s)

        view = View(
            face_ids,
            voice_ids,
            embed_fn("face", face_ids),
            embed_fn("voice", voice_ids),
            is_list=True,
        )
        return cls(
            pairs=pairs,
            head=head,
            train_rows=train_rows,
            is_gender_list=bool(is_gender_list),
            attrs=attrs,
            face_inv=face_inv,
            voice_inv=voice_inv,
            view=view,
            embed_fn=embed_fn,
        )

    @property
    def sims(self) -> np.ndarray:
        if self.view.M is None:
            raise RuntimeError("no base score step has run")
        return self.view.M[self.face_inv, self.voice_inv]

    def with_view(self, view: View) -> ScoreContext:
        return replace(self, view=view)

    def attr(self, modality: str, sha1s: np.ndarray) -> np.ndarray:
        if self.attrs is None:
            raise ValueError("this step needs attribute lookups (attrs=...), none were given")
        p = np.asarray(self.attrs(modality, sha1s), dtype=np.float64).ravel()
        if p.shape != (len(sha1s),) or not np.isfinite(p).all():
            raise ValueError(f"{modality} attribute lookup returned bad values")
        return p

    def train_files(self, modality: str) -> tuple[np.ndarray, np.ndarray]:
        """Unique training files of one modality and their identities."""
        col = f"{modality}_sha1"
        uniq = self.train_rows.drop_duplicates(col)
        return uniq[col].to_numpy(), uniq.identity.to_numpy()

    def train_embed(self, modality: str) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings (current embed_fn) of the unique training files, with identities."""
        key = ("train_embed", modality, id(self.embed_fn))
        if key not in self.memo:
            ids, ident = self.train_files(modality)
            self.memo[key] = (self.embed_fn(modality, ids), ident)
        return self.memo[key]


def base_matrix(base: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise base scores between rows of a (faces) and rows of b (voices)."""
    cos = l2n(np.asarray(a, dtype=np.float64)) @ l2n(np.asarray(b, dtype=np.float64)).T
    if base == "cosine":
        return cos
    if base == "neg_l2":
        return np.negative(np.sqrt(np.clip(2.0 - 2.0 * cos, 0.0, None)))
    raise ValueError(f"unknown base score {base!r}")
