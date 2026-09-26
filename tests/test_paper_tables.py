from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from flag.ledger import COLUMNS
from flag.paper.tables import TBD, build, main, tex_escape


def _ledger(path: Path) -> None:
    def row(sub_id, phase, t, hyp, eers):
        r = {c: None for c in COLUMNS}
        r.update(sub_id=sub_id, phase=phase, created_utc=t, hypothesis=hyp)
        tags = ["no_gender_English", "no_gender_Bangla", "gender_English", "gender_Bangla"]
        if eers:
            r.update({f"dev_{k}": v for k, v in zip(tags, eers, strict=True)})
            r["dev_overall"] = sum(eers) / 4
        return r

    rows = [
        row("p001", "progress", "2026-10-01T00:00:00Z", "baseline as_is", [30, 40, 32, 44]),
        row(
            "p002", "progress", "2026-10-02T00:00:00Z", "wespeaker & arcface_r50", [20, 30, 22, 32]
        ),
        row("p003", "progress", "2026-10-03T00:00:00Z", "worse 50%", [40, 40, 40, 40]),
        row("p004", "progress", "2026-10-04T00:00:00Z", "pending", None),
        row("e001", "eval", "2026-11-12T00:00:00Z", "final", [21, 31, 23, 33]),
    ]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)


def _run(runs: Path, name: str, overall: float, with_summary: bool = True) -> None:
    d = runs / name
    d.mkdir(parents=True)
    cv = pd.DataFrame(
        {
            "fold": ["0", "pooled", "ci_low", "ci_high"],
            "Std-En": [30.0, 31.5, 28.0, 35.0],
            "Std-Un": [float("nan")] * 4,
            "Gen-En": [40.0, 41.0, 38.0, 44.0],
            "Gen-Un": [float("nan")] * 4,
            "overall": [35.0, overall, 33.0, 39.0],
        }
    )
    cv.to_csv(d / "cv.csv", index=False)
    if with_summary:
        (d / "summary.json").write_text(
            json.dumps({"config": "configs/head_provided.yaml", "config_hash": "ab12cd34"})
        )


def test_missing_inputs_give_tbd_tables(tmp_path):
    out = tmp_path / "tables"
    written = build(tmp_path / "no.csv", tmp_path / "no_runs", tmp_path / "no_abl", out)
    assert {p.name for p in written} == {
        "main_results.tex",
        "dev_results.tex",
        "local_cv.tex",
        "ablation.tex",
        "fairness.tex",
    }
    for p in written:
        text = p.read_text()
        assert TBD in text
        assert not any(ch.isdigit() for ch in text.split("\\hline")[2])  # body has no numbers


def test_dev_table_has_running_best_and_escapes(tmp_path):
    _ledger(tmp_path / "ledger.csv")
    out = tmp_path / "tables"
    build(tmp_path / "ledger.csv", tmp_path / "runs", tmp_path / "abl", out)
    dev = out.joinpath("dev_results.tex").read_text()
    assert "p004" not in dev and "e001" not in dev  # no result / eval phase
    assert r"wespeaker \& arcface\_r50" in dev
    assert r"worse 50\%" in dev
    # overall 36.50, 26.00, 40.00 -> running best 36.50, 26.00, 26.00
    lines = [ln for ln in dev.splitlines() if ln.startswith("p00")]
    assert [ln.split("&")[-1].strip(" \\") for ln in lines] == ["36.50", "26.00", "26.00"]
    main_tex = out.joinpath("main_results.tex").read_text()
    assert "Dev & 20.00 & 30.00 & 22.00 & 32.00 & 26.00" in main_tex
    assert "Eval & 21.00 & 31.00 & 23.00 & 33.00 & 27.00" in main_tex


def test_local_cv_ablation_and_fairness(tmp_path):
    _ledger(tmp_path / "ledger.csv")
    runs = tmp_path / "runs"
    _run(runs, "20261001T000000Z_aaaa1111", 36.25)
    _run(runs, "20261002T000000Z_bbbb2222", 30.0, with_summary=False)
    (runs / "no_cv").mkdir()
    abl = tmp_path / "abl"
    abl.mkdir()
    (abl / "a.md").write_text(
        "# base\n- stage: baseline\n- sub_id: `p001`\nrun: 20261001T000000Z_aaaa1111\n"
    )
    (abl / "b.md").write_text("stage: encoders\nsub_id: p002\n")
    (abl / "c.md").write_text("stage: nonsense\n")
    out = tmp_path / "tables"
    main(
        [
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--runs",
            str(runs),
            "--ablations",
            str(abl),
            "--out",
            str(out),
        ]
    )

    cv = out.joinpath("local_cv.tex").read_text()
    assert "31.50 [28.0, 35.0]" in cv
    assert r"head\_provided (ab12cd34)" in cv
    assert "20261002T000000Z\\_bbbb2222" in cv

    ab = out.joinpath("ablation.tex").read_text()
    rows = {ln.split("&")[0].strip(): ln for ln in ab.splitlines() if "&" in ln}
    assert "36.25" in rows["FOP baseline (provided features)"]
    assert "36.50" in rows["FOP baseline (provided features)"]
    assert (
        TBD in rows["+ stronger frozen encoders"] and "26.00" in rows["+ stronger frozen encoders"]
    )
    assert rows["+ score fusion"].count(TBD) == 2

    fair = out.joinpath("fairness.tex").read_text()
    eng = next(ln for ln in fair.splitlines() if ln.startswith("English"))
    # best local run is overall 30.0: Std-En 31.5, Gen-En 41.0; dev best p002: 20 / 22
    assert eng.replace(" ", "") == r"English(heard)&31.50&41.00&9.50&20.00&22.00&2.00\\"


def test_tex_escape_truncates():
    assert tex_escape("a" * 60, max_len=10) == "aaaaaaa..."
    assert tex_escape("x_y {z}") == r"x\_y \{z\}"
