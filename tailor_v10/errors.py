"""tailor_v10 step 1 (2026-10-31): where p027's gender-track error comes from, on the local holdout CV trials only
(training identities; dev and eval inputs are not read). CPU, no training.

For every CV cell: EER of p027 and of each member kind (mean of its 6 members). On the gender cells: errors at the
EER threshold (false accepts among negatives, false rejects among positives) against all trials of their class, by
face-voice age gap (calibrated as the score cue), gender confidence, voice speech length; how errors concentrate on
identities; and how correlated the member kinds are.

TV_ROOT=tailor_v7/x8 python tailor_v10/errors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
from flag.metrics import eer  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot, run_dir  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v10" / "runs"
KINDS = C.M
TAGS = ["e_s2_g09", "g_peg_g09", "g_pemc_g09", "e_s2_s345", "g_peg_s345", "g_pemc_s345"]
P027 = [f"{m}_{t}" for t in TAGS for m in KINDS]


def threshold(y, s) -> float:
    """Score threshold at the EER point (FAR = FRR) on the trial grid."""
    t = np.unique(s)
    far = np.array([(s[y == 0] >= x).mean() for x in t])
    frr = np.array([(s[y == 1] < x).mean() for x in t])
    return float(t[np.argmin(np.abs(far - frr))])


def speech(vr: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    out = np.full(len(rows), np.nan)
    src, sha = vr.source.to_numpy()[rows], vr.sha1.to_numpy()[rows]
    for s in np.unique(src):
        it = pd.read_parquet(D.FEAT / s / "items_voice.parquet")
        col = "speech" if "speech" in it else "dur"
        m = src == s
        out[m] = it.drop_duplicates("sha1").set_index("sha1")[col].reindex(sha[m]).to_numpy(np.float64)
    return out


def binned(name, x, err, bins) -> str:
    c = pd.cut(x, bins)
    g = pd.DataFrame({"b": c, "e": err}).groupby("b", observed=True).e.agg(["mean", "size"])
    return f"  {name}: " + "  ".join(f"{i} {100 * r['mean']:.1f}% (n {int(r['size'])})" for i, r in g.iterrows())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with snapshot(member_snapshot(P027)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
    sims = {n: np.load(run_dir(n) / "cv_sim.npy").astype(np.float64) for n in P027}
    fam = np.mean(list(sims.values()), 0)
    ref = np.load(run_dir("fam12_g09_s6") / "cv_sim.npy").astype(np.float64)
    print(f"check family = mean of members: max diff {np.abs(fam - ref).max():.1e}")
    kind = {k: np.mean([sims[f"{k}_{t}"] for t in TAGS], 0) for k in KINDS}
    tag = {t: np.mean([sims[f"{k}_{t}_{s}"] for k in KINDS for s in ("g09", "s345")], 0) for t in ("e_s2", "g_peg", "g_pemc")}

    cells = sorted(np.unique(trials.cell))
    rows = []
    for c in cells:
        m = trials.cell == c
        r = {"cell": c, "p027": 100 * eer(trials.label[m], fam[m])}
        r.update({k.removeprefix("p2r1_"): 100 * eer(trials.label[m], v[m]) for k, v in kind.items()})
        r.update({t: 100 * eer(trials.label[m], v[m]) for t, v in tag.items()})
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("cell")
    pd.set_option("display.width", 250)
    print("\nEER per CV cell: p027, member kinds (6 members each), encoder tags (8 each)")
    print(tab.round(2).to_string())
    tab.to_csv(OUT / "errors_cells.csv")

    age_gap = -10.0 * cues["age_age_cv"]  # |face age - calibrated voice age|, years
    pf = D.p_male("face", fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face])
    pv = D.p_male("voice", vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice])
    sp = speech(vr, trials.voice)
    vid = vr.identity.to_numpy()[trials.voice]
    fid = fr.identity.to_numpy()[trials.face]
    print("\nGender cells: error rate at the EER threshold by trial property (FA = negatives scored above it,"
          " FR = positives below it)")
    for c in [c for c in cells if c.endswith("/gender")]:
        m = trials.cell == c
        y, s = trials.label[m], fam[m]
        t = threshold(y, s)
        fa = (y == 0) & (s >= t)
        fr_ = (y == 1) & (s < t)
        print(f"{c}: EER {tab.loc[c, 'p027']:.2f}, FA {fa.sum()} of {(y == 0).sum()}, FR {fr_.sum()} of {(y == 1).sum()}")
        neg, pos = y == 0, y == 1
        print(binned("FA by age gap (y)", age_gap[m][neg], fa[neg], [-0.1, 3, 6, 10, 15, 60]))
        print(binned("FR by age gap (y)", age_gap[m][pos], fr_[pos], [-0.1, 3, 6, 10, 15, 60]))
        conf = np.minimum(np.abs(pf[m] - 0.5), np.abs(pv[m] - 0.5)) * 2
        print(binned("FA by min gender confidence", conf[neg], fa[neg], [-0.01, 0.5, 0.8, 0.95, 1.0]))
        print(binned("FR by voice speech (s)", sp[m][pos], fr_[pos], [0, 2, 3, 5, 8, 100]))
        print(binned("FA by voice speech (s)", sp[m][neg], fa[neg], [0, 2, 3, 5, 8, 100]))
        # identity concentration: share of all errors carried by the worst 20% voice identities
        e = pd.Series((fa | fr_).astype(float), index=vid[m]).groupby(level=0).agg(["sum", "size"])
        e = e.sort_values("sum", ascending=False)
        k = max(1, int(round(0.2 * len(e))))
        print(f"  identities {len(e)}: worst 20% carry {100 * e['sum'][:k].sum() / max(e['sum'].sum(), 1):.0f}% of errors;"
              f" per-identity error rate p10/p50/p90 {np.percentile(e['sum'] / e['size'], [10, 50, 90]).round(2).tolist()}")
        # FA: is the impostor face identity the one the voice's own faces look like? face-face cosine not available
        # without encoders here, so: are FAs concentrated on a few impostor face identities?
        f = pd.Series(fa[neg].astype(float), index=fid[m][neg]).groupby(level=0).agg(["sum", "size"])
        f = f.sort_values("sum", ascending=False)
        k = max(1, int(round(0.2 * len(f))))
        print(f"  impostor face identities {len(f)}: worst 20% draw {100 * f['sum'][:k].sum() / max(f['sum'].sum(), 1):.0f}% of FAs")
        ks = list(kind)
        cor = np.corrcoef([kind[x][m] for x in ks])
        print("  kind score correlation: " + ", ".join(f"{a.removeprefix('p2r1_')}~{b.removeprefix('p2r1_')} {cor[i, j]:.2f}"
                                                         for i, a in enumerate(ks) for j, b in enumerate(ks) if j > i))
        # how often does each kind get the trial right at its own EER threshold (agreement)
        right = np.array([((kind[x][m] >= threshold(y, kind[x][m])) == (y == 1)) for x in ks])
        print(f"  trials all 4 kinds wrong {100 * (~right).all(0).mean():.1f}%, at least one wrong {100 * (~right).any(0).mean():.1f}%,"
              f" family wrong {100 * ((s >= t) != (y == 1)).mean():.1f}%")


if __name__ == "__main__":
    main()
