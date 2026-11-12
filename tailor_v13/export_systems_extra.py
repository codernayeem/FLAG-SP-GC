"""tailor_v13 export step C2 (USER 2026-11-12: up to dev est 20): eval zips for systems and unique members with
18 <= dev est < MAXDEV that step C did not write. Dev estimator values come from export_systems.csv (step C computed
them for every system and unique member); only the eval lists are scored here. Updates export_systems.csv.
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src MAXDEV=20 nice .venv/bin/python tailor_v13/export_systems_extra.py
"""
import os
import pandas as pd
from tv1 import data as D
from tv1 import estimate as E
from tv2 import evallists as EL
from tv2.system import score

REPO = D.REPO
OUT = REPO / "subs" / "eval" / "all"
CSV = REPO / "tailor_v13/runs/export_systems.csv"


def main() -> None:
    maxdev = float(os.environ.get("MAXDEV", 20))
    df = pd.read_csv(CSV)
    need = df.eval_zip.isna() & (df.dev_est < maxdev) & df.get("error", pd.Series([None] * len(df))).isna()
    need &= ~((df.kind == "member") & df.same_as.notna())
    ev = EL.pairs("eval")
    for sysname in sorted(df[need].system.unique()):
        rows = df[need & (df.system == sysname)]
        res = score(sysname, ev, source="lists_eval")
        for i, r in rows.iterrows():
            tag = f"sys__{sysname}" if r.kind == "system" else f"mem__{sysname}__{r.member}"
            sim = res.sim if r.kind == "system" else res[f"sim:{r.member}"]
            E.write_dev_zip(sim, ev, OUT / f"{tag}.zip")
            df.loc[i, "eval_zip"] = os.path.relpath(OUT / f"{tag}.zip", REPO)
        df.to_csv(CSV, index=False)
        print(sysname, len(rows), "zips", flush=True)
    print("done; zips now:", df.eval_zip.notna().sum())


if __name__ == "__main__":
    main()
