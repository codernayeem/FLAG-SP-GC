"""Stage E: greedy forward encoder selection for one modality (PLAN.md).

    python model_selection/forward.py face  [--steps 8]
    python model_selection/forward.py voice [--steps 9]
"""

from __future__ import annotations

import argparse

import numpy as np

import core as C

TOP, SEEDS = 3, (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mod", choices=["face", "voice"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--pool", default="")
    a = ap.parse_args()
    pool = a.pool.split(",") if a.pool else (C.FACE_POOL if a.mod == "face" else C.VOICE_POOL)
    steps = a.steps or (8 if a.mod == "face" else 9)
    path = C.RESULTS / f"forward_{a.mod}.csv"
    stage = f"fwd_{a.mod}"

    def go(sel, seed):
        face = sel if a.mod == "face" else None
        voice = sel if a.mod == "voice" else None
        return C.run(stage, path, face, voice, None, seed)

    for s in SEEDS:  # reference: the system's sets
        C.run("system", C.RESULTS / "system_ref.csv", None, None, None, s)
    cur: list[str] = []
    for step in range(1, steps + 1):
        cand = [e for e in pool if e not in cur]
        if not cand:
            break
        s0 = {e: go(cur + [e], 0)["mean"] for e in cand}
        top = sorted(cand, key=s0.get)[:TOP]
        m3 = {e: np.mean([go(cur + [e], s)["mean"] for s in SEEDS]) for e in top}
        best = min(top, key=m3.get)
        cur = cur + [best]
        print(f"== {a.mod} step {step}: add {best} -> {m3[best]:.3f} (top3 {[(e, round(m3[e], 3)) for e in top]})",
              flush=True)
        with open(C.RESULTS / f"forward_{a.mod}_path.txt", "a") as fh:
            fh.write(f"{step}\t{best}\t{m3[best]:.4f}\t{'+'.join(cur)}\n")


if __name__ == "__main__":
    main()
