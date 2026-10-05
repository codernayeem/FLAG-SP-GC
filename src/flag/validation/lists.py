"""Official lists (dev now, eval later) in the common trial-list schema."""

from __future__ import annotations

import pandas as pd

from flag.config import LIST_KEYS
from flag.validation.pairs import LIST_COLUMNS


def official_lists(rows: pd.DataFrame, split: str = "dev") -> dict[tuple[str, str], pd.DataFrame]:
    out = {}
    for track, lang in LIST_KEYS:
        g = rows[(rows.split == split) & (rows.track == track) & (rows.lang == lang)]
        g = g.sort_values("row_in_list")
        out[(track, lang)] = pd.DataFrame(
            {
                "pair_id": g.pair_id.to_numpy(),
                "voice_row": g.row_id.to_numpy(),
                "face_row": g.row_id.to_numpy(),
                "voice_sha1": g.voice_sha1.to_numpy(),
                "face_sha1": g.face_sha1.to_numpy(),
                "voice_path": g.voice_path.to_numpy(),
                "face_path": g.face_path.to_numpy(),
            },
            columns=LIST_COLUMNS,
        )
    return out
