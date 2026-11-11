"""tailor_v13 step 9 reading: variant - baseline per family, on the eval-like benchmark (labelled, no eval data) and on
the dev estimator (same fold runs' dev predictions, mean over folds 1-4 and members). Paired by fold and list draw.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python tailor_v13/families_eval.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evallike as EV  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv2.family import run_dir  # noqa: E402
from tv2.system import snapshot  # noqa: E402

B = ["p2r1_fn_r100_clip_l12_g_peg_g09", "p2r1_fn_r100_clip_l12_g_pemg"]
FAMS = {  # family -> (variant members, baseline members, what the dev era decided)
    "noregion": ([f"{b}_noregion" for b in B], B, "SA id groups + late phase ON (tailor_v3/v4 lever)"),
    "nolate": ([f"{b}_nolate" for b in B], B, "two-phase late sampling ON"),
    "nce": ([f"{b}_nce" for b in B], B, "SigLIP loss chosen over InfoNCE (p023)"),
    "noaud24": ([f"{b}_noaud24" for b in B], B, "aud24_l12 voice block ON"),
    "novb2": ([f"{b}_novb2" for b in B], B, "vb2_samr100ft voice ON (p021)"),
    "nope": ([f"{B[0]}_nope"], [B[0]], "PE-Core G face ON (p026)"),
    "steps2k": ([f"{b}_steps2k" for b in B], B, "4000 steps"),
    "steps6k": ([f"{b}_steps6k" for b in B], B, "4000 steps (variant 6000)"),
    "steps8k": ([f"{b}_steps8k" for b in B], B, "4000 steps (variant 8000)"),
    "late60": ([f"{b}_late60" for b in B], B, "late phase from 0.85 (variant 0.6)"),
    "sa2x": ([f"{b}_sa2x" for b in B], B, "SA shares 0.1 (variant 0.2)"),
    "lateheavy": ([f"{b}_lateheavy" for b in B], B, "late SA 0.25 (variant 0.35, vox2dev 0)"),
    "nor34": (["p2r1_fn_r100_clip_l12_g_peg_s0_nor34", "p2r1_fn_r100_clip_l12_g_pemg_nor34"], B, "r34 voice kept (tailor_v11)"),
    "emo6": (["p2r1_fn_r100_clip_l12_g_peg_s0_emo6", "p2r1_fn_r100_clip_l12_g_pemg_emo6"], B, "emotion block rejected (v12)"),
    "al618": (["p2r1_fn_r100_clip_l12_g_peg_s0_al618", "p2r1_fn_r100_clip_l12_g_pemg_al618"], B, "aud24 l6/l18 rejected (v11)"),
}
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)


def ready(members: list[str]) -> bool:
    try:
        return all((run_dir(f"{m}_k{k}") / "models" / "seed2.pt").exists() for m in members for k in EV.FOLDS)
    except FileNotFoundError:
        return False


def dev_est(members: list[str], tag: str) -> float:
    pairs = D.dev_pairs()
    sims = [pd.read_parquet(run_dir(f"{m}_k{k}") / "dev_sim.parquet").sim.to_numpy() for m in members for k in EV.FOLDS]
    z = E.write_dev_zip(pd.Series(np.mean(sims, 0), index=pairs.index), pairs, D.REPO / "subs/v13_dev/fam" / f"{tag}.zip")
    out = subprocess.run([str(D.REPO / ".venv/bin/python"), str(D.REPO / "ground_truth_v0/new/evaluate_submission.py"),
                          str(z)], capture_output=True, text=True, check=True).stdout
    v = [float(m.group(3)) for m in ROW.finditer(out)]
    assert len(v) == 4
    return float(np.mean(v))


def main() -> None:
    (D.REPO / "subs/v13_dev/fam").mkdir(parents=True, exist_ok=True)
    fams = [f for f in (sys.argv[1:] or FAMS) if ready(FAMS[f][0])]
    print("families ready:", fams, flush=True)
    rows = []
    with snapshot(EV.SNAP):
        data = {}
        for k in EV.FOLDS:
            t = EV.make_lists(k)
            data[k] = (t, EV.lists_key(t), EV.cues(k, t))
        for f in fams:
            var, base, note = FAMS[f]
            per = []
            for k in EV.FOLDS:
                t, key, cu = data[k]
                ev = {}
                for side, mem in (("var", var), ("base", base)):
                    s = EV.score(np.mean([EV.member_base(m, k, t, key) for m in mem], 0), cu, t)
                    ev[side] = EV.list_eers(t, s).set_index(["cell", "draw"]).eer
                per.append((ev["var"] - ev["base"]).rename("d").reset_index().assign(fold=k))
            d = pd.concat(per)
            sets = d.groupby(["fold", "draw"]).d.mean()
            cell = d.groupby("cell").d.mean()
            dv, db = dev_est(var, f"{f}_var"), dev_est(base, f"{f}_base")
            rows.append({"family": f, "dev_era_decision": note, "bench_d": sets.mean(),
                         "bench_se": sets.std(ddof=1) / np.sqrt(len(sets)),
                         **{f"bench_d_{c.replace('/', '_')}": cell[c] for c in EV.CELLS},
                         "dev_est_d": dv - db, "dev_est_var": dv, "dev_est_base": db})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(EV.OUT / "families.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["family", "dev_era_decision", "dev_est_d", "bench_d", "bench_se"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
