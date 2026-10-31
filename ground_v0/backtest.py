"""Back-test a dev pseudo ground truth against REAL CodaBench results of our own past submissions (ledger.csv).

For every ledger row with four dev cells and a zip on disk: EER of the zip against the pseudo labels (ours), and the
old estimator's EER (black box); then per-cell mean absolute error and Spearman rank correlation vs CodaBench, for
both. A pseudo truth that is closer to the real labels tracks CodaBench better. No upload is involved.

python -m ground_v0.backtest m1_k40both
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from flag.metrics import eer
from flag.submit import read_zip
from ground_v0 import common as C

CELL_COLS = {"no_gender/English": "dev_no_gender_English", "no_gender/Bangla": "dev_no_gender_Bangla",
             "gender/English": "dev_gender_English", "gender/Bangla": "dev_gender_Bangla"}


def ours(zip_path, lab: pd.DataFrame) -> dict[str, float]:
    sub = read_zip(zip_path)
    out = {}
    for t, lang in C.CELLS:
        lt = lab[(lab.track == t) & (lab.lang == lang)].set_index("pair_id")
        sim = -sub[(t, lang)].reindex(lt.index).to_numpy()  # every ledger zip: lower = same
        out[f"{t}/{lang}"] = 100 * eer(lt.label.to_numpy(), sim)
    out["overall"] = float(np.mean(list(out.values())))
    return out


def main(name: str) -> None:
    lab = pd.read_parquet(C.OUT / f"dev_{name}_labels.parquet")
    led = pd.read_csv(C.REPO / "ledger.csv", dtype=str)
    rows = []
    for r in led.itertuples():
        real = {k: pd.to_numeric(getattr(r, c), errors="coerce") for k, c in CELL_COLS.items()}
        z = C.REPO / str(r.zip_path)
        if any(np.isnan(v) for v in real.values()) or not z.exists():
            continue
        real["overall"] = float(np.mean(list(real.values())))
        o, e = ours(z, lab), C.estimator(z)
        rows.append({"sub": r.sub_id, **{f"real:{k}": v for k, v in real.items()},
                     **{f"new:{k}": v for k, v in o.items()}, **{f"old:{k}": e.get(k, np.nan) for k in real}})
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / f"backtest_{name}.csv", index=False)
    keys = [*CELL_COLS, "overall"]
    print(f"{len(df)} submissions with real CodaBench cells: {' '.join(df['sub'])}")
    print(f"{'cell':18s} {'MAE new':>8s} {'MAE old':>8s} {'bias new':>9s} {'bias old':>9s} {'rho new':>8s} {'rho old':>8s}")
    for k in keys:
        rn, ro = df[f"new:{k}"] - df[f"real:{k}"], df[f"old:{k}"] - df[f"real:{k}"]
        sn, so = spearmanr(df[f"new:{k}"], df[f"real:{k}"])[0], spearmanr(df[f"old:{k}"], df[f"real:{k}"])[0]
        print(f"{k:18s} {rn.abs().mean():8.2f} {ro.abs().mean():8.2f} {rn.mean():9.2f} {ro.mean():9.2f} {sn:8.3f} {so:8.3f}")
    print(df[["sub", "real:overall", "new:overall", "old:overall"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
