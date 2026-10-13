"""Probe sweep: every variant trains the two probe heads and their 2-head family; one summary row per variant.

TV_ROOT=tailor_v5 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src python tailor_v5/probe.py tailor_v5/sweeps/x.yaml

sweep yaml: {heads: {a: tailor_v5/configs/head_a.yaml, b: ...}, runs: [{name: ..., set: [k=v, ...]}, ...]}
Run names: <name>__a, <name>__b, family <name>. Variants whose family row already exists in results.csv are skipped
(resumable). --shard i/n runs only the variants with index % n == i, so n workers can share the GPU (n <= 2).
A failed head run is retried once. Summary: tailor_v5/probe_summary.csv (family CV/EST + per head).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from tv2.run import locked

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("TV_ROOT", REPO / "tailor_v5")).resolve()
RESULTS = ROOT / "results.csv"
SUMMARY = ROOT / "probe_summary.csv"
COLS = ["cv:cv_overall", "est:overall", "est:ng_en", "est:ng_bn", "est:g_en", "est:g_bn"]


def rows() -> pd.DataFrame:
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["name"])


def call(args: list[str], log: Path) -> int:
    with log.open("a") as fh:
        return subprocess.run([sys.executable, "-m", *args], stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode


def summarise(name: str, heads: list[str]) -> dict:
    d = rows().drop_duplicates("name", keep="last").set_index("name")
    out = {"name": name}
    for k in [name] + [f"{name}__{h}" for h in heads]:
        tag = "fam" if k == name else k.split("__")[1]
        for c in COLS:
            out[f"{tag}:{c.split(':')[1]}"] = d.loc[k, c] if k in d.index and c in d else float("nan")
    return out


def main() -> None:
    sw = yaml.safe_load(Path(sys.argv[1]).read_text())
    heads = sw["heads"]
    i, n = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 and sys.argv[2] == "--shard" else (0, 1)
    logs = ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for k, run in enumerate(sw["runs"]):
        name = run["name"]
        if k % n != i:
            continue
        if name in set(rows().name):
            print(f"skip {name} (done)", flush=True)
            continue
        t0 = time.time()
        for h, cfg in heads.items():
            for attempt in (1, 2):
                rc = call(["tv2.run", cfg, "--name", f"{name}__{h}", "--set", *run.get("set", [])], logs / f"{name}.log")
                if rc == 0:
                    break
                print(f"{name}__{h} failed (rc {rc}, attempt {attempt})", flush=True)
        members = ",".join(f"{name}__{h}" for h in heads)
        call(["tv2.family", name, "--ng", members, "--g", members], logs / f"{name}.log")
        s = summarise(name, list(heads))
        with locked(SUMMARY):
            pd.concat([pd.read_csv(SUMMARY) if SUMMARY.exists() else pd.DataFrame(), pd.DataFrame([s])],
                      ignore_index=True).to_csv(SUMMARY, index=False)
        print(f"{name}: fam CV {s['fam:cv_overall']} EST {s['fam:overall']} "
              f"(ng_en {s['fam:ng_en']} ng_bn {s['fam:ng_bn']} g_en {s['fam:g_en']} g_bn {s['fam:g_bn']}) "
              f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
