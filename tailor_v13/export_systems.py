"""tailor_v13 export step C (USER 2026-11-12): eval zips for every frozen system (dev est < 18) and for each of its
members scored the way the system scores it (system score_override + face flip). p022 / p023 are skipped (language
switch, non-compliant). Identical (member, override, flip) combinations are written once.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python tailor_v13/export_systems.py
-> subs/eval/all/sys__<system>.zip, subs/eval/all/mem__<system>__<member>.zip, tailor_v13/runs/export_systems.csv
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from tv1 import data as D
from tv1 import estimate as E
from tv2 import evallists as EL
from tv2.system import SYSTEMS, score

REPO = D.REPO
OUT = REPO / "subs" / "eval" / "all"
TMP = REPO / "tailor_data" / "work" / "export" / "devzips"
SKIP = {"p022_fam6_add100ft_full_agecue_en", "p023_fam6_d1_siglip_full"}
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)
SHORT = {("no_gender", "English"): "ng_en", ("no_gender", "Bangla"): "ng_bn", ("gender", "English"): "g_en",
         ("gender", "Bangla"): "g_bn"}


def est(z: Path) -> dict:
    out = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "ground_truth_v0/new/evaluate_submission.py"), str(z)],
                         capture_output=True, text=True, check=True).stdout
    d = {SHORT[(m.group(1), m.group(2))]: float(m.group(3)) for m in ROW.finditer(out)}
    d["overall"] = float(np.mean(list(d.values())))
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    dev, ev = D.dev_pairs(), EL.pairs("eval")
    rows, seen = [], {}
    for sd in sorted(SYSTEMS.iterdir()):
        name = sd.name
        if not (sd / "system.json").exists() or name in SKIP:
            continue
        meta = json.loads((sd / "system.json").read_text())
        try:
            rd, re_ = score(name, dev), score(name, ev, source="lists_eval")
        except Exception as e:  # noqa: BLE001
            rows.append({"kind": "system", "name": name, "error": repr(e)[:300]})
            print(rows[-1], flush=True)
            continue
        zd = E.write_dev_zip(rd.sim, dev, TMP / f"sys__{name}.zip")
        e = est(zd)
        base = {"system": name, "score_override": json.dumps(meta.get("score_override", {})),
                "face_flip": bool(meta.get("face_flip")), "n_members": len(meta["members"])}
        r = {"kind": "system", "name": f"sys__{name}", **base, "dev_est": e["overall"],
             **{f"dev_{k}": v for k, v in e.items() if k != "overall"}}
        if e["overall"] < 18:
            E.write_dev_zip(re_.sim, ev, OUT / f"sys__{name}.zip")
            r["eval_zip"] = os.path.relpath(OUT / f"sys__{name}.zip", REPO)
        rows.append(r)
        print({k: r[k] for k in ("name", "dev_est")}, flush=True)
        for run, m in meta["members"].items():
            key = (run, base["score_override"], base["face_flip"])
            tag = f"mem__{name}__{run}"
            if key in seen:  # same member scored the same way in an earlier system
                rows.append({"kind": "member", "name": tag, **base, "member": run, "same_as": seen[key]})
                continue
            seen[key] = tag
            zd = E.write_dev_zip(rd[f"sim:{run}"], dev, TMP / f"{tag}.zip")
            e = est(zd)
            r = {"kind": "member", "name": tag, **base, "member": run, "run_dir": m["run_dir"],
                 "face": "+".join(m["face"]), "voice": "+".join(m["voice"]), "dev_est": e["overall"],
                 **{f"dev_{k}": v for k, v in e.items() if k != "overall"}}
            if e["overall"] < 18:
                E.write_dev_zip(re_[f"sim:{run}"], ev, OUT / f"{tag}.zip")
                r["eval_zip"] = os.path.relpath(OUT / f"{tag}.zip", REPO)
            rows.append(r)
        pd.DataFrame(rows).to_csv(REPO / "tailor_v13/runs/export_systems.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "tailor_v13/runs/export_systems.csv", index=False)
    print(df.groupby("kind").agg(n=("name", "size"), zips=("eval_zip", "count")))


if __name__ == "__main__":
    main()
