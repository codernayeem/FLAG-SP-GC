"""P0.2 INSTRUMENT: error anatomy of a system on the eval estimator (primary labels) per cell: at the cell's EER
threshold, false accepts by (face identity, voice identity) cluster pair and false rejects by identity. Also the
relation of errors to gender agreement (MiVOLO face p_male vs voice p_male of the clusters)."""
import io
import sys
import zipfile

import numpy as np
import pandas as pd

import read as R


def zip_sim(path: str) -> np.ndarray:
    e = R.ev()
    out = np.full(len(e), np.nan)
    with zipfile.ZipFile(path) as zf:
        for t, lang in R.CELLS:
            cond = "heard" if lang == "English" else "unheard"
            n = [x for x in zf.namelist() if x == f"{t}/sub_score_v4_{lang}_{cond}.txt" or x.endswith(f"/{t}/sub_score_v4_{lang}_{cond}.txt")][0]
            s = pd.read_csv(io.BytesIO(zf.read(n)), sep=r"\s+", header=None, names=["pair_id", "score"],
                            dtype={0: str}).set_index("pair_id").score
            m = ((e.track == t) & (e.lang == lang)).to_numpy()
            out[m] = -s.reindex(e.pair_id[m]).to_numpy()  # zip = distance (lower = same)
    assert not np.isnan(out).any()
    return out


def anatomy(sim: np.ndarray, label: str) -> str:
    e = R.ev().assign(s=sim)
    lines = [f"## {label}"]
    for (t, lang), cn in zip(R.CELLS, R.CN):
        g = e[(e.track == t) & (e.lang == lang)]
        y = g.y.to_numpy()
        thr_grid = np.sort(g.s.to_numpy())
        fa = np.array([(g.s[y == 0] >= th).mean() for th in thr_grid])
        fr = np.array([(g.s[y == 1] < th).mean() for th in thr_grid])
        th = thr_grid[np.argmin(np.abs(fa - fr))]
        neg, pos = g[y == 0], g[y == 1]
        fan = neg[neg.s >= th]
        frn = pos[pos.s < th]
        pc = fan.groupby(["fc", "vf"]).size().sort_values(ascending=False)
        tot = neg.groupby(["fc", "vf"]).size()
        top3 = pc.head(3).sum() / max(1, len(fan))
        lines.append(f"### {cn}: EER {R.eer(y, g.s.to_numpy()):.2f}; {len(fan)} false accepts of {len(neg)} negatives, "
                     f"{len(frn)} false rejects of {len(pos)} positives; top-3 identity pairs hold {100*top3:.0f}% of FA")
        top = pd.DataFrame({"fa": pc.head(8), "neg": tot.reindex(pc.head(8).index)})
        top["rate"] = (top.fa / top.neg).round(2)
        lines.append("top false-accept identity pairs (face cluster, voice's face cluster):\n" + top.to_string())
        fr_id = frn.groupby("fc").size()
        pos_id = pos.groupby("fc").size()
        lines.append("false-reject rate per identity: " + str((fr_id / pos_id).fillna(0).round(2).to_dict()))
    return "\n".join(lines)


if __name__ == "__main__":
    print(anatomy(zip_sim(sys.argv[1]), sys.argv[1]))
