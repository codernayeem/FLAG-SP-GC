"""Lane D readings (INSTRUMENT for D1; D2 uses a probe trained on training voices only). Sides: E = English-side
system, O = other-side system (plain means of families). D1 = list-language switch (forbidden in a system; upper
bound). D2 = per-trial soft gate p_en(voice) * E + (1 - p_en) * O, and a hard gate at 0.5."""
import sys

import numpy as np
import pandas as pd

import read as R

PROBE = sys.argv[1] if len(sys.argv) > 1 else "probe_eval_1aud24_l12"


def main():
    e = R.ev()
    p = pd.read_parquet(R.REPO / f"tailor_data/work/v15/{PROBE}.parquet").set_index("voice_sha1").p_en
    pe = p.reindex(e.voice_sha1).to_numpy()
    en = (e.lang == "English").to_numpy()
    sg, ml = R.fam("S:"), R.fam("M:")
    ref = (sg + ml) / 2
    sides = {"E=mlp O=sg": (ml, sg), "E=sg+mlp O=sg": (ref, sg), "E=mlp O=sg+mlp": (ml, ref)}
    rows = [{"cand": "ref sg+mlp", **R.reading(ref)}]
    for nm, (a, b) in sides.items():
        # sims of two systems are on comparable cosine scales (same towers family); no rescaling
        rows.append({"cand": f"D1 list switch {nm}", **R.reading(np.where(en, a, b), ref)})
        rows.append({"cand": f"D2 soft {nm}", **R.reading(pe * a + (1 - pe) * b, ref)})
        rows.append({"cand": f"D2 hard {nm}", **R.reading(np.where(pe > 0.5, a, b), ref)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
