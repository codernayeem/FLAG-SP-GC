"""Rewrite tailor_v1/STATUS.md from results.csv: python -m tv1.status [notes...]"""

from __future__ import annotations

import sys

import pandas as pd

from tv1.run import RESULTS, ROOT

COLS = [("est:overall", "EST"), ("est:ng_en", "ng_en"), ("est:ng_bn", "ng_bn"), ("est:g_en", "g_en"), ("est:g_bn", "g_bn"),
        ("cv:cv_overall", "CV"), ("cv:flag_heard/no_gender", "flag ng"), ("cv:flag_heard/gender", "flag g"),
        ("cv:mav_unheard/no_gender", "mav-un ng"), ("cv:mav_unheard/gender", "mav-un g")]


def main() -> None:
    d = pd.read_csv(RESULTS)
    t = d[["stamp", "name"] + [c for c, _ in COLS if c in d]].rename(columns=dict(COLS))
    best = t.sort_values("EST").head(10)
    lines = ["# tailor_v1 status (auto: python -m tv1.status)", "",
             "EST = ground-truth estimator (not CodaBench; -1.5 to +2 vs CodaBench). CV = local validation v3. EER %.", ""]
    lines += ["## Best 10 by estimator", "", best.to_markdown(index=False, floatfmt=".2f"), "",
              "## All runs (newest last)", "", t.to_markdown(index=False, floatfmt=".2f"), ""]
    notes = ROOT / "NOTES.md"
    if notes.exists():
        lines += [notes.read_text()]
    (ROOT / "STATUS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
