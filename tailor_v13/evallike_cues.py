"""Cue-weight readings on the eval-like benchmark (cached model parts of evallike.py; no new scoring)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evallike as EV
from tv2.system import snapshot

def main():
    cand = sys.argv[1] if len(sys.argv) > 1 else "p032"
    rows = []
    with snapshot(EV.SNAP):
        for k in EV.FOLDS:
            t = EV.make_lists(k); key = EV.lists_key(t); cu = EV.cues(k, t)
            base = np.load(EV.CACHE / f"k{k}_{key}" / f"_cand_{cand}.npy")
            ng = np.array([c.endswith("/no_gender") for c in t.cell])
            for wa_ng in (0.0, 0.06, 0.12):
                for wa_g in (0.0, 0.06, 0.12, 0.2, 0.3):
                    for conf in (True, False):
                        for wg in (0.0, 0.09, 0.15):
                            a = cu["age"] * (cu["conf"] if conf else 1.0)
                            s = base + wg * cu["same"] * ng + np.where(ng, wa_ng, wa_g) * a
                            e = EV.list_eers(t, s)
                            for c, x in e.groupby("cell"):
                                rows.append({"fold": k, "cell": c, "wa_ng": wa_ng, "wa_g": wa_g, "conf": conf, "wg": wg, "eer": x.eer.mean()})
    df = pd.DataFrame(rows)
    df.to_csv(EV.OUT / f"evallike_cues_{cand}.csv", index=False)
    pd.set_option("display.width", 200)
    g = df[df.cell.str.endswith("/gender")].groupby(["wa_g", "conf"]).eer.mean().unstack().round(3)
    print("gender lists (mean of FLAG + MAV), by age weight on gender lists:"); print(g)
    n = df[df.cell.str.endswith("/no_gender")].groupby(["wa_ng", "wg", "conf"]).eer.mean().unstack().round(3)
    print("no_gender lists, by age weight x gender weight:"); print(n)
    print("per cell at p032 setting vs best gender setting:")
    print(df[(df.conf) & (df.wg == 0.09) & (df.wa_ng == 0.06)].groupby(["wa_g", "cell"]).eer.mean().unstack().round(2))

if __name__ == "__main__":
    main()
