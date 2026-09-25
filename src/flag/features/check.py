"""Train-only sanity checks for cached encoders (P03/P04). Never looks at dev content.

    python -m flag.features.check face arcface_r50 adaface_ir101 vggface_fc7
    python -m flag.features.check voice wespeaker_r293 ecapa_sb ecapa_provided

Unimodal verification EER on training identities: 4,000 same-modality trials, half same-identity
(different files), half different-identity. Also gender accuracy of face_attr against the metadata.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from flag.data.index import load_index
from flag.features import cache
from flag.metrics import eer


def unimodal_eer(
    train: pd.DataFrame, modality: str, encoder: str, n: int = 4000, seed: int = 0
) -> float:
    files = train.drop_duplicates(f"{modality}_sha1")[[f"{modality}_sha1", "identity"]]
    files.columns = ["sha1", "identity"]
    emb = cache.lookup(encoder, files.sha1)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    by_id = files.reset_index(drop=True).groupby("identity").indices
    ids = [i for i, v in by_id.items() if len(v) > 1]
    a, b, y = [], [], []
    for k in range(n):
        if k % 2 == 0:
            i = ids[rng.integers(len(ids))]
            p, q = rng.choice(by_id[i], 2, replace=False)
            y.append(1)
        else:
            i, j = rng.choice(list(by_id), 2, replace=False)
            p, q = rng.choice(by_id[i]), rng.choice(by_id[j])
            y.append(0)
        a.append(p)
        b.append(q)
    sims = (emb[a] * emb[b]).sum(1)
    return 100 * eer(np.array(y), sims)


def face_gender_accuracy(train: pd.DataFrame) -> float:
    files = train.drop_duplicates("face_sha1")
    attr = cache.lookup("face_attr", files.face_sha1)
    pred = np.where(attr[:, 0] > 0.5, "m", "f")
    return 100 * float((pred == files.gender.to_numpy()).mean())


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    modality, encoders = argv[0], argv[1:]
    train = load_index()
    train = train[train.split == "train"]
    for enc in encoders:
        try:
            print(
                f"{modality} {enc}: train verification EER {unimodal_eer(train, modality, enc):.2f}%"
            )
        except (FileNotFoundError, KeyError) as e:
            print(f"{modality} {enc}: not available ({e})")
    if modality == "face":
        try:
            print(f"face_attr gender accuracy on train faces: {face_gender_accuracy(train):.2f}%")
        except FileNotFoundError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
