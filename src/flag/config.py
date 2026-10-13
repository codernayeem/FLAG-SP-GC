"""Global switches and data paths.

Scores inside this package are always SIMILARITIES (higher = same person).
`SCORE_SIGN` is applied in exactly one place: `flag.submit.write_zip`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Rule switches (see CLAUDE.md). Change only with a log entry in docs/log/.
# ---------------------------------------------------------------------------

# +1: submit similarity as is. -1: submit negated similarity (a distance-like score).
# None until the day-1 CodaBench direction check is recorded in the ledger.
SCORE_SIGN: int | None = (
    -1
)  # day-1 check 2026-09-26: raw L2 distances 39.29, negated 60.71 (lower = same)

# Models whose training data contains Bengali speech stay off until organisers allow them.
ALLOW_BENGALI_PRETRAINED: bool = False

# External identities (MAV-Celeb v1/v3, VoxCeleb2). Future work by user decision (2026-09-26):
# enable only when the user explicitly asks, even if the organisers allow it.
ALLOW_EXTERNAL_DATA: bool = True  # user decision 2026-09-26: use MAV-Celeb v1/v3 now

# Tier A: per-list normalisation, AS-norm with unlabelled cohorts, same-modality smoothing.
# FORBIDDEN by the organisers' FAQ email (relayed 2026-10-05): no score normalisation, calibration, cohort
# construction or clustering derived from test data.
TRANSDUCTIVE_TIER_A: bool = False

# Tier B: anything using pair-list co-occurrence structure. FORBIDDEN, never enable.
TRANSDUCTIVE_TIER_B: bool = False
assert TRANSDUCTIVE_TIER_B is False, "TRANSDUCTIVE_TIER_B is forbidden (CLAUDE.md)"

# ---------------------------------------------------------------------------
# Lists and submission naming
# ---------------------------------------------------------------------------

TRACKS: tuple[str, ...] = ("no_gender", "gender")
LANGS: tuple[str, ...] = ("English", "Bangla")
HEARD: dict[str, str] = {"English": "heard", "Bangla": "unheard"}
LIST_KEYS: tuple[tuple[str, str], ...] = tuple((t, lang) for t in TRACKS for lang in LANGS)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "Dataset"


def runs_dir() -> Path:
    """Where experiments write runs/ (overridable so Kaggle jobs write into /kaggle/working)."""
    return Path(os.environ.get("FLAG_RUNS", REPO_ROOT / "runs"))


def docs_dir() -> Path:
    return Path(os.environ.get("FLAG_DOCS", REPO_ROOT / "docs"))


def submission_filename(lang: str) -> str:
    return f"sub_score_v4_{lang}_{HEARD[lang]}.txt"


# ---------------------------------------------------------------------------
# Paths. The released archives nest folders (dev_set/dev_set, train_set/train_set/train_set);
# resolve them by looking for marker files instead of hard-coding the depth.
# ---------------------------------------------------------------------------


def _find_dir(root: Path, marker: str, max_depth: int = 4) -> Path:
    """Return the shallowest directory under `root` that contains `marker`."""
    frontier = [root]
    for _ in range(max_depth + 1):
        for d in frontier:
            if (d / marker).exists():
                return d
        frontier = [c for d in frontier for c in sorted(d.iterdir()) if c.is_dir()]
    raise FileNotFoundError(f"no directory containing {marker!r} under {root}")


@dataclass(frozen=True)
class Paths:
    data_root: Path
    train_list_dir: Path  # holds train_English.txt, faces/, voices/
    train_features_dir: Path  # holds faces/ and voices/ CSVs
    dev_root: Path  # holds gender/ and no_gender/
    gender_meta: Path
    work: Path  # generated artefacts (index, caches)

    @property
    def train_list(self) -> Path:
        return self.train_list_dir / "train_English.txt"

    def dev_list(self, track: str, lang: str) -> Path:
        return self.dev_root / track / f"{lang}_test.txt"

    def dev_features(self, track: str, lang: str, modality: str) -> Path:
        return self.dev_root / track / "features" / f"{lang}_test_{modality}.csv"

    def train_features(self, modality: str) -> Path:
        return self.train_features_dir / modality / f"train_English_{modality}.csv"


def get_paths(data_root: str | os.PathLike | None = None) -> Paths:
    root = Path(data_root or os.environ.get("FLAG_DATA", DEFAULT_DATA)).resolve()
    if not root.exists():
        raise FileNotFoundError(f"FLAG_DATA not found: {root}")
    train_list_dir = _find_dir(root, "train_English.txt")
    train_features_dir = _find_dir(root, "features/faces/train_English_faces.csv") / "features"
    dev_root = _find_dir(root, "no_gender/English_test.txt")

    meta_env = os.environ.get("FLAG_GENDER_META")
    candidates = [Path(meta_env)] if meta_env else []
    candidates += [root / "meta_file_train_set.csv", root.parent / "meta_file_train_set.csv"]
    gender_meta = next((c for c in candidates if c.exists()), candidates[-1])

    work = Path(os.environ.get("FLAG_WORK", REPO_ROOT / "data")).resolve()
    return Paths(root, train_list_dir, train_features_dir, dev_root, gender_meta, work)
