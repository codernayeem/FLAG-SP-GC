"""Write the organiser features into the feature-cache layout (vggface_fc7, ecapa_provided).

One row per unique file content. Identical faces have identical provided embeddings. Identical voices
can differ slightly between lists (extraction jitter, cosine >= 0.997); their copies are averaged.

    python -m flag.features.provided_cache
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from flag.data.provided import load_all
from flag.features import cache
from flag.ledger import git_sha

SOURCES = {
    "vggface_fc7": ("face", "VGGFace fc7 4096-d, organiser-provided features"),
    "ecapa_provided": (
        "voice",
        "ECAPA-TDNN 192-d (yangwang825/ecapa-tdnn-vox2), organiser-provided",
    ),
}


def main() -> int:
    rows, emb = load_all()
    for encoder, (modality, desc) in SOURCES.items():
        sha = rows[f"{modality}_sha1"].to_numpy()
        codes, uniq = pd.factorize(sha)
        sums = np.zeros((len(uniq), emb[modality].shape[1]), np.float64)
        np.add.at(sums, codes, emb[modality])
        mean = sums / np.bincount(codes)[:, None]
        first = rows.groupby(f"{modality}_sha1")[f"{modality}_path"].first()
        index = pd.DataFrame({"sha1": uniq, "path": first.reindex(uniq).to_numpy()})
        d = cache.write(
            encoder,
            index,
            mean.astype(np.float32),
            {
                "checkpoint": desc,
                "preprocessing": "as provided; duplicates averaged",
                "git_sha": git_sha(),
            },
        )
        print(f"{encoder}: {len(index)} unique files -> {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
