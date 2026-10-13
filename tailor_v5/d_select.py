"""D selection (tailor_v5): pre-registered rules that turn the d_screen results into the next stages.

TV_ROOT=tailor_v5 python tailor_v5/d_select.py confirm | combine | final | report

Scores are probe-family (heads a + b) numbers from probe_summary.csv: local CV overall and the estimator overall (NOT
CodaBench). Deltas are against the reference of the same seed set (d_ref: seeds 0-2, dc_ref: seeds 10-14).
  z = dCV / 0.15 + dEST / 0.35        (rough seed noise of each number; negative = better)
  confirm  screen variants with z <= -1, dCV <= +0.10 and dEST <= +0.30 ("passed"), best first, at most 5; if fewer
           than 3 pass, fill up to 3 with the best remaining z < 0 ("potential"). They re-run with seeds 10-14 as
           dc_<name>, together with dc_ref.        -> sweeps/d_confirm.yaml
  winner   confirm z <= -0.5, dCV <= +0.10, dEST <= +0.30, and mean(screen z, confirm z) <= -1
  combine  winners that change disjoint settings (CONFLICTS below), best two and best three together, seeds 10-14
                                                   -> sweeps/d_combo.yaml (may have no runs)
  final    the best of winners and combinations by confirm z (a combination must beat its best part); prints its extra
           --set entries, one per line (nothing if there is no winner) -> fam6 holdout + full in sweeps/f_d.sh
  report   every table -> analysis/d_study.md
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("TV_ROOT", REPO / "tailor_v5")).resolve()
SW = ROOT / "sweeps"
NOISE_CV, NOISE_EST = 0.15, 0.35
CONF = ["seed=10", "seeds=5"]
# settings that must not be combined (a fusion tower ignores the concat-tower options; siglip replaces the contrastive
# loss and its options; the memory does not combine with mixed identities)
CONFLICTS = [
    {"model.fusion", "model.block_drop", "model.block_gate", "model.adapter", "model.hidden"},
    {"model.loss", "model.nce_margin", "model.hcl_beta", "model.label_smooth", "model.learn_tau", "train.xbm"},
    {"train.xbm", "train.mixup"},
    {"model.tau", "model.learn_tau"},
]


def summary() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "probe_summary.csv").drop_duplicates("name", keep="last").set_index("name")
    return s[["fam:cv_overall", "fam:overall", "fam:ng_en", "fam:ng_bn", "fam:g_en", "fam:g_bn"]].rename(
        columns=lambda c: c.split(":")[1])


def screen_runs() -> dict[str, list[str]]:
    return {r["name"]: r["set"] for r in yaml.safe_load((SW / "d_screen.yaml").read_text())["runs"]}


def table(names: list[str], ref: str) -> pd.DataFrame:
    s = summary()
    names = [n for n in names if n in s.index]
    t = s.loc[names].copy()
    t["dCV"] = (t.cv_overall - s.loc[ref, "cv_overall"]).round(2)
    t["dEST"] = (t.overall - s.loc[ref, "overall"]).round(2)
    t["z"] = (t.dCV / NOISE_CV + t.dEST / NOISE_EST).round(2)
    return t


def ok(row, zmax: float) -> bool:
    return row.z <= zmax and row.dCV <= 0.10 and row.dEST <= 0.30


def extra(name: str) -> list[str]:
    """The variant's own settings (its --set entries after the shared p022 recipe of d_ref)."""
    runs = screen_runs()
    return runs[name][len(runs["d_ref"]):]


def keys(sets: list[str]) -> set[str]:
    return {kv.split("=", 1)[0] for kv in sets}


def compatible(names: list[str]) -> bool:
    ks = [keys(extra(n)) for n in names]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if ks[i] & ks[j]:
                return False
            if any((ks[i] & g) and (ks[j] & g) for g in CONFLICTS):
                return False
    return True


def write(name: str, runs: list[dict]) -> None:
    heads = yaml.safe_load((SW / "d_screen.yaml").read_text())["heads"]
    (SW / f"{name}.yaml").write_text(yaml.safe_dump({"heads": heads, "runs": runs}, sort_keys=False, width=250))
    print(f"{name}: {[r['name'] for r in runs]}", file=sys.stderr)


def screened() -> pd.DataFrame:
    t = table([n for n in screen_runs() if n != "d_ref"], "d_ref").sort_values("z")
    t["status"] = ["passed" if ok(r, -1.0) else "" for r in t.itertuples()]
    return t


def picked() -> list[str]:
    t = screened()
    p = list(t.index[t.status == "passed"][:5])
    for n in t.index[(t.status != "passed") & (t.z < 0)]:
        if len(p) >= 3:
            break
        p.append(n)
    return p


def confirmed() -> pd.DataFrame:
    sc = screened()
    names = [f"dc_{n}" for n in picked()]
    t = table(names, "dc_ref")
    t["screen_z"] = [sc.loc[n[3:], "z"] for n in t.index]
    t["winner"] = [ok(r, -0.5) and (r.z + r.screen_z) / 2 <= -1.0 for r in t.itertuples()]
    return t.sort_values("z")


def combos() -> list[list[str]]:
    w = [n[3:] for n in confirmed().query("winner").index]
    out = []
    for k in (2, 3):
        chosen: list[str] = []  # greedy: the best winners compatible with every better one already chosen
        for n in w:
            if compatible([*chosen, n]):
                chosen.append(n)
            if len(chosen) == k:
                break
        if len(chosen) == k and chosen not in out:
            out.append(chosen)
    return out


def combo_name(parts: list[str]) -> str:
    return "dk_" + "+".join(p[2:] for p in parts)


def main(stage: str) -> None:
    base = screen_runs()["d_ref"]
    if stage == "confirm":
        runs = [{"name": "dc_ref", "set": [*base, *CONF]}]
        runs += [{"name": f"dc_{n}", "set": [*base, *extra(n), *CONF]} for n in picked()]
        write("d_confirm", runs)
    elif stage == "combine":
        runs = [{"name": combo_name(c), "set": [*base, *[e for n in c for e in extra(n)], *CONF]} for c in combos()]
        write("d_combo", runs)
    elif stage == "final":
        t = confirmed().query("winner")
        if t.empty:
            return
        cand = {n[3:]: (r.z, extra(n[3:])) for n, r in t.iterrows()}
        best_single = min(r.z for r in t.itertuples())
        for c in combos():
            n = combo_name(c)
            ct = table([n], "dc_ref")
            if n in ct.index and ok(ct.loc[n], -0.5) and ct.loc[n, "z"] < best_single:
                cand[n] = (ct.loc[n, "z"], [e for p in c for e in extra(p)])
        best = min(cand, key=lambda k: cand[k][0])
        print(f"final: {best} (confirm z {cand[best][0]})", file=sys.stderr)
        print("\n".join(cand[best][1]))
    elif stage == "report":
        md = ["# tailor_v5 D: fusion and loss study (probe family = heads a + b; EST = estimator, not CodaBench)", "",
              f"z = dCV/{NOISE_CV} + dEST/{NOISE_EST} against the reference of the same seed set. Rules: d_select.py.",
              "", "## Screen (seeds 0-2, reference d_ref)", "", screened().to_markdown(), ""]
        s = summary()
        if "dc_ref" in s.index:
            md += ["## Confirmation (seeds 10-14, reference dc_ref)", "", confirmed().to_markdown(), ""]
            ks = [combo_name(c) for c in combos()]
            if any(k in s.index for k in ks):
                md += ["## Combinations (seeds 10-14)", "", table(ks, "dc_ref").to_markdown(), ""]
        (ROOT / "analysis" / "d_study.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
