"""How well local CV predicts the leaderboard (P01 step 6).

python -m flag.validation.calibration
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.stats import spearmanr

from flag import ledger

MIN_RESULTS = 8


def local_vs_dev(path=None) -> tuple[int, float | None]:
    """(number of submissions with both numbers, Spearman rho of local vs dev overall)."""
    df = ledger.load(path) if path is not None else ledger.load()
    both = df.dropna(subset=["local_overall", "dev_overall"])
    if len(both) < MIN_RESULTS:
        return len(both), None
    rho = spearmanr(both.local_overall.to_numpy(), both.dev_overall.to_numpy())[0]
    return len(both), float(rho)


def main() -> int:
    n, rho = local_vs_dev()
    if rho is None:
        print(f"{n} submissions have local and dev numbers; need {MIN_RESULTS} for a correlation")
    else:
        print(f"Spearman(local overall, dev overall) over {n} submissions: {rho:.3f}")
        if not np.isfinite(rho) or rho < 0.5:
            print("WARNING: local CV tracks the leaderboard poorly; revisit the pair builder")
    return 0


if __name__ == "__main__":
    sys.exit(main())
