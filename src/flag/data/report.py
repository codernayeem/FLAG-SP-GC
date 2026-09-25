"""Sanity report over the index. Reports numbers; never adjusts them.

python -m flag.data.report
"""

from __future__ import annotations

import sys
import wave
from itertools import combinations

import numpy as np
import pandas as pd

from flag.config import LIST_KEYS, get_paths
from flag.data.index import load_index

EXPECTED_PAIRS = {
    ("train", "train", "English"): 6485,
    ("dev", "gender", "English"): 982,
    ("dev", "gender", "Bangla"): 1468,
    ("dev", "no_gender", "English"): 1008,
    ("dev", "no_gender", "Bangla"): 1406,
}
# From the first profiling pass, which hashed provided feature rows rounded to 5 decimals.
# Here sharing is measured by file content (sha1), so small differences are possible.
PROFILED_SHARED = {
    ("English", "gender|no_gender", "face"): 26,
    ("English", "gender|no_gender", "voice"): 98,
    ("Bangla", "gender|no_gender", "face"): 74,
    ("Bangla", "gender|no_gender", "voice"): 179,
    ("no_gender", "English|Bangla", "face"): 38,
}


def wav_seconds(path) -> tuple[float, int, int]:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate(), w.getframerate(), w.getnchannels()


def list_table(index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, track, lang), g in index.groupby(["split", "track", "lang"], sort=False):
        rows.append(
            {
                "list": f"{split}/{track}/{lang}",
                "pairs": len(g),
                "expected": EXPECTED_PAIRS.get((split, track, lang)),
                "uniq_faces": g.face_sha1.nunique(),
                "uniq_voices": g.voice_sha1.nunique(),
                "max_face_reuse": int(g.face_sha1.value_counts().max()),
                "max_voice_reuse": int(g.voice_sha1.value_counts().max()),
            }
        )
    return pd.DataFrame(rows)


def shared_table(index: pd.DataFrame) -> pd.DataFrame:
    dev = index[index.split == "dev"]
    sets = {
        (t, lang, m): set(dev.loc[(dev.track == t) & (dev.lang == lang), f"{m}_sha1"])
        for t, lang in LIST_KEYS
        for m in ("face", "voice")
    }
    rows = []
    for (t1, l1), (t2, l2) in combinations(LIST_KEYS, 2):
        for m in ("face", "voice"):
            n = len(sets[(t1, l1, m)] & sets[(t2, l2, m)])
            key = None
            if l1 == l2:
                key = (l1, "gender|no_gender", m)
            elif t1 == t2 == "no_gender":
                key = ("no_gender", "English|Bangla", m)
            rows.append(
                {
                    "a": f"{t1}/{l1}",
                    "b": f"{t2}/{l2}",
                    "modality": m,
                    "shared_files": n,
                    "profiled": PROFILED_SHARED.get(key),
                }
            )
    train_sets = {m: set(index.loc[index.split == "train", f"{m}_sha1"]) for m in ("face", "voice")}
    for m in ("face", "voice"):
        dev_set = set(dev[f"{m}_sha1"])
        rows.append(
            {
                "a": "train",
                "b": "dev(any)",
                "modality": m,
                "shared_files": len(train_sets[m] & dev_set),
                "profiled": None,
            }
        )
    return pd.DataFrame(rows)


def identity_table(index: pd.DataFrame) -> pd.DataFrame:
    tr = index[index.split == "train"]
    per_id = tr.groupby("identity").size()
    g = tr.drop_duplicates("identity").gender.value_counts()
    return pd.DataFrame(
        [
            {
                "identities": per_id.size,
                "male": int(g.get("m", 0)),
                "female": int(g.get("f", 0)),
                "min": int(per_id.min()),
                "median": float(per_id.median()),
                "max": int(per_id.max()),
            }
        ]
    )


def duration_table(index: pd.DataFrame, root) -> pd.DataFrame:
    rows = []
    for (split, lang), g in index.groupby(["split", "lang"], sort=False):
        files = g.drop_duplicates("voice_sha1").voice_path
        info = [wav_seconds(root / p) for p in files]
        d = np.array([x[0] for x in info])
        fmt = {(x[1], x[2]) for x in info}
        rows.append(
            {
                "split": split,
                "lang": lang,
                "files": len(d),
                "p5": round(float(np.percentile(d, 5)), 2),
                "p50": round(float(np.percentile(d, 50)), 2),
                "p95": round(float(np.percentile(d, 95)), 2),
                "min": round(float(d.min()), 2),
                "max": round(float(d.max()), 2),
                "sr_channels": sorted(fmt),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    paths = get_paths()
    index = load_index(paths)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    lists = list_table(index)
    print("== pairs per list ==\n", lists.to_string(index=False), "\n")
    print(
        "== files shared between dev lists (by sha1) ==\n",
        shared_table(index).to_string(index=False),
        "\n",
    )
    print("== train identities ==\n", identity_table(index).to_string(index=False), "\n")
    print(
        "== voice durations (unique files, seconds) ==\n",
        duration_table(index, paths.data_root).to_string(index=False),
    )
    mismatched = lists[lists.pairs != lists.expected]
    if len(mismatched):
        print("\nWARNING: pair counts differ from expected:\n", mismatched.to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
