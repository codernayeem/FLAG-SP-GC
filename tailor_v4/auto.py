"""tailor_v4 unattended pipeline (USER REQUEST 2026-10-10: start v4 so that it needs little supervision).

nohup setsid env TV_ROOT=tailor_v4 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src nice -n 5 .venv/bin/python \
    tailor_v4/auto.py >> tailor_v4/runs/auto.out 2>&1 &

Stages (each resumable: probe.py skips variants whose family row exists; finished family runs are skipped):
1. Probe (2 probe heads + 2-head family, seeds 0-2): p019 recipe on snapshot s1 (reference) and on s2, plus group
   balances sa/savb, a Hindi/other split of savb, more South Asian share, per-clip sampling.
2. Confirm the 3 best s2 variants (lowest probe CV + EST) and the s2 baseline with 5 new seeds (10-14).
3. Winner = lowest confirm CV + EST among s2 variants. Full family (4 fam6 members): holdout twin -> CV, all
   identities -> EST.
4. If it beats p019 on BOTH (family holdout CV < 16.69 and full EST < 21.39): zip to subs/, freeze as p020 (+ idsets,
   read-only), verify. The E: password zip and the ledger row wait for the user.
Every decision is written to tailor_v4/STATUS.md.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "tailor_v4"
RESULTS, SUMMARY, STATUS = ROOT / "results.csv", ROOT / "probe_summary.csv", ROOT / "STATUS.md"
IDS = "tailor_data/work/idsets"
S1 = "rows_snapshot={voxblink2: {voice: 15971, face: 16014}}"
S2 = "rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
SNAP2 = "voxblink2:voice=32326,face=32569"
P019 = {"cv": 16.69, "est": 21.39}
MEMBERS = ["p2r1_fn_r100_clip_l12", "p2r1_fn_r100_fc7_clip_l12", "p2r1_mlp_l12", "p2r1_fn_farl_cliph_l12"]
HEADS = {"a": "tailor_v4/configs/head_a.yaml", "b": "tailor_v4/configs/head_b.yaml"}
OTHER1 = {"flag": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.4, "vox2test": 0.05, "voxblink2": 0.05}
OTHER2 = {"flag": 0.3, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.05, "vox2test": 0.025, "voxblink2": 0.025}


def fmt(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {v:g}" if isinstance(v, float) else f"{k}: {v}" for k, v in d.items()) + "}"


def variant(snap: str, groups: dict, sa1: dict, sa2: dict, extra=(), other1=None) -> list[str]:
    """groups: {name: idset file}; sa1/sa2: shares of the South Asian groups in phase 1 / late phase."""
    o1 = dict(other1 or OTHER1)
    return [snap, f"train.id_groups={fmt({g: f'{IDS}/{f}' for g, f in groups.items()})}",
            f"train.shares={fmt({**o1, **sa1})}",
            f"train.late={{from: 0.85, shares: {fmt({**OTHER2, **sa2})}}}", *extra]


SPLIT1 = {"sa": "vox2dev_southasia.txt", "savb": "vb2_southasia_s1.txt"}
SPLIT2 = {"sa": "vox2dev_southasia.txt", "savb": "vb2_southasia_s2.txt"}
LANG2 = {"sa": "vox2dev_southasia.txt", "savbhi": "vb2_southasia_s2_hi.txt", "savbo": "vb2_southasia_s2_oth.txt"}
VARIANTS = {
    "ref_s1": variant(S1, SPLIT1, {"sa": 0.1, "savb": 0.1}, {"sa": 0.25, "savb": 0.25}),  # = p019 recipe
    "s2_5050": variant(S2, SPLIT2, {"sa": 0.1, "savb": 0.1}, {"sa": 0.25, "savb": 0.25}),
    "s2_4060": variant(S2, SPLIT2, {"sa": 0.08, "savb": 0.12}, {"sa": 0.2, "savb": 0.3}),
    "s2_3070": variant(S2, SPLIT2, {"sa": 0.06, "savb": 0.14}, {"sa": 0.15, "savb": 0.35}),
    "s2_lang": variant(S2, LANG2, {"sa": 0.1, "savbhi": 0.05, "savbo": 0.05},
                       {"sa": 0.25, "savbhi": 0.125, "savbo": 0.125}),
    "s2_lang4060": variant(S2, LANG2, {"sa": 0.08, "savbhi": 0.06, "savbo": 0.06},
                           {"sa": 0.2, "savbhi": 0.15, "savbo": 0.15}),
    "s2_sa30": variant(S2, SPLIT2, {"sa": 0.12, "savb": 0.18}, {"sa": 0.2, "savb": 0.3},
                       other1={**OTHER1, "vox2dev": 0.3}),
    "s2_rows": variant(S2, SPLIT2, {"sa": 0.1, "savb": 0.1}, {"sa": 0.25, "savb": 0.25}, extra=["train.within=rows"]),
}
CONFIRM = ["seed=10", "seeds=5"]


def note(msg: str) -> None:
    line = f"- {time.strftime('%Y-%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with STATUS.open("a") as fh:
        fh.write(line + "\n")


def results() -> pd.DataFrame:
    return pd.read_csv(RESULTS).drop_duplicates("name", keep="last").set_index("name")


def sweep(name: str, runs: dict[str, list[str]]) -> None:
    path = ROOT / "sweeps" / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"heads": HEADS, "runs": [{"name": k, "set": v} for k, v in runs.items()]},
                                   sort_keys=False, width=200))
    subprocess.run([sys.executable, str(ROOT / "probe.py"), str(path)], cwd=REPO, check=True)


def py(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], cwd=REPO, check=True)


def family(tag: str, sets: list[str], full: bool) -> str:
    sfx = f"{tag}_full" if full else tag
    done = set(results().index) if RESULTS.exists() else set()
    names = []
    for m in MEMBERS:
        n = f"{m}_{sfx}"
        if n not in done:
            py("tv2.run", f"tailor_v2/configs/p4fam/{m}.yaml", "--name", n, "--set",
               *(["holdout=false"] if full else []), *sets)
        names.append(n)
    fam = f"fam6_{sfx}"
    if fam not in done:
        py("tv2.family", fam, "--ng", ",".join(names), "--g", ",".join(names))
    return fam


def score(name: str) -> tuple[float, float]:
    r = results().loc[name]
    return float(r["cv:cv_overall"]), float(r["est:overall"])


def main() -> None:
    os.environ.setdefault("TV_ROOT", "tailor_v4")
    if not STATUS.exists():
        STATUS.write_text("# tailor_v4 automatic run (tailor_v4/auto.py)\n\nSnapshot s2: VoxBlink2 voice 32,326 / face "
                          "32,569 rows; 6,190 South Asian VoxBlink2 speakers (Hindi 4,487, other 1,703). p019: holdout "
                          "CV 16.69, EST 21.39 (CodaBench 17.90).\n\n")
    note("stage 1: probe sweep (seeds 0-2)")
    sweep("p1_probe", VARIANTS)
    tab = {k: score(k) for k in VARIANTS}
    for k, (cv, est) in tab.items():
        note(f"probe {k}: CV {cv:.2f} EST {est:.2f} (sum {cv + est:.2f})")
    s2 = sorted((k for k in VARIANTS if k.startswith("s2_")), key=lambda k: sum(tab[k]))
    pick = list(dict.fromkeys([*s2[:3], "s2_5050"]))
    note(f"stage 2: confirm with seeds 10-14: {pick} + ref_s1")
    sweep("p2_confirm", {f"c_{k}": VARIANTS[k] + CONFIRM for k in [*pick, "ref_s1"]})
    conf = {k: score(f"c_{k}") for k in [*pick, "ref_s1"]}
    for k, (cv, est) in conf.items():
        note(f"confirm {k}: CV {cv:.2f} EST {est:.2f} (sum {cv + est:.2f})")
    win = min(pick, key=lambda k: sum(conf[k]))
    note(f"stage 3: winner {win}; full fam6 family (holdout twin, then all identities)")
    tag = f"v4{win[2:]}"  # e.g. v4_4060
    fam_h = family(tag, VARIANTS[win], full=False)
    fam_f = family(tag, VARIANTS[win], full=True)
    cv, est_h = score(fam_h)
    _, est = score(fam_f)
    note(f"family {fam_h}: CV {cv:.2f} EST {est_h:.2f}; {fam_f}: EST {est:.2f} (p019 CV 16.69, EST 21.39)")
    if not (cv < P019["cv"] and est < P019["est"]):
        note("RESULT: does not beat p019 on both; nothing frozen. Zip stays in the family run dir.")
        note("DONE")
        return
    run = sorted((ROOT / "runs").glob(f"*_{fam_f}"))[-1]
    sub = REPO / "subs" / f"tailor_v4_{fam_f}.zip"
    shutil.copy2(run / f"{fam_f}.zip", sub)
    sysname = f"p020_{fam_f}"
    members = ",".join(f"{m}_{tag}_full" for m in MEMBERS)
    py("tv2.system", "freeze", sysname, "--ng", members, "--g", members, "--snapshot", SNAP2,
       "--note", f"tailor_v4 auto winner {win}")
    sd = REPO / "tailor_data" / "systems" / sysname
    (sd / "idsets").mkdir()
    for f in {*(SPLIT2 if "lang" not in win else LANG2).values()}:
        shutil.copy2(REPO / IDS / f, sd / "idsets" / f)
    py("tv2.system", "verify", sysname, "--zip", str(sub.relative_to(REPO)))
    subprocess.run(["chmod", "-R", "a-w", str(sd)], check=True)
    note(f"RESULT: beats p019 on both. Zip {sub.relative_to(REPO)}; frozen {sysname} (verify output in auto.out). "
         "TODO with the user: E: password zip, ledger p020, SYSTEMS.md, CodaBench upload.")
    note("DONE")


if __name__ == "__main__":
    main()
