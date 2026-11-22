"""Sensitivity of the validation EER to the settings of configs/system.yaml (variants in configs/sweep.yaml).

Every variant changes one setting, is trained with the validation identities left out (as fvmatch.validate) once
per seed, and is scored on the validation lists. Scoring-weight variants rescore the base models. Results are
appended to work/sweep/runs.csv (a finished run is skipped when the sweep is restarted).

    python -m fvmatch.sweep             # run all variants (GPU)
    python -m fvmatch.sweep --summary   # table per setting: mean and std over seeds, difference to the base
    python -m fvmatch.sweep --table     # results/config_table.tex from the summary (rows listed in configs/sweep.yaml)
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch
import yaml

from fvmatch import data as D
from fvmatch import paths
from fvmatch import score as SC
from fvmatch import split as SP
from fvmatch import validate as V

SWEEP = paths.REPO / "configs" / "sweep.yaml"
BASE = "base"
TABLE = paths.REPO / "results" / "config_table.tex"


def setting(cfg: dict, key: str):
    for k in key.split("."):
        cfg = cfg[k]
    return cfg


def put(cfg: dict, key: str, value) -> None:
    *head, last = key.split(".")
    for k in head:
        cfg = cfg[k]
    if last not in cfg:
        raise KeyError(key)
    cfg[last] = value


def variants(sweep: dict, part: str) -> list[tuple[str, object]]:
    return [("+".join(v["keys"]), x) for v in sweep.get(part, []) for x in v["values"]]


def variant_config(cfg: dict, name: str, value) -> dict:
    c = copy.deepcopy(cfg)
    for k in name.split("+"):
        put(c, k, value)
    return c


def run_id(name: str, value, seed: int) -> str:
    return f"{name}={json.dumps(value)}|seed={seed}"


def evaluate(t: pd.DataFrame, ck: dict, path) -> dict:
    torch.save(ck, path)
    sim = V.similarities(t, path)
    return {**V.summary(V.report(t, sim))}


def main() -> None:
    from fvmatch import train as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=str(SWEEP))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    out = paths.work() / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    runs_p = out / "runs.csv"
    if a.summary:
        runs_path = runs_p if runs_p.exists() else paths.REPO / "results" / "config_validation_runs.csv"
        return summarize(read_runs(runs_path), yaml.safe_load(open(a.sweep)))
    if a.table:
        summary_path = out / "summary.csv" if (out / "summary.csv").exists() else paths.REPO / "results" / "config_validation.csv"
        runs_path = runs_p if runs_p.exists() else paths.REPO / "results" / "config_validation_runs.csv"
        tex = latex(pd.read_csv(summary_path), read_runs(runs_path), yaml.safe_load(open(a.sweep)))
        TABLE.write_text(tex)
        return print(tex + f"wrote {TABLE}")

    sweep = yaml.safe_load(open(a.sweep))
    cfg = T.load_config()
    done = set(read_runs(runs_p).run) if runs_p.exists() else set()
    t = SP.validation_lists()
    held = set(SP.validation_ids())
    age_map = list(SC.age_calibration(held))
    fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
    ck_path = out / "current.pt"

    def record(row: dict) -> None:
        pd.DataFrame([row]).to_csv(runs_p, mode="a", header=not runs_p.exists(), index=False)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    jobs = [(BASE, None)] + variants(sweep, "train")
    for seed in sweep["seeds"]:
        for name, value in jobs:
            c = cfg if name == BASE else variant_config(cfg, name, value)
            rid = run_id(name, value, seed)
            score_ids = [run_id(n, x, seed) for n, x in variants(sweep, "score")] if name == BASE else []
            if rid in done and all(s in done for s in score_ids):
                continue
            model, _ = T.fit(c, fbank, vbank, held, seed=seed, log=lambda *_: None)
            ck = {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": c,
                  "face_dims": [D.cache_dim(e) for e in c["face"]],
                  "voice_dims": [D.cache_dim(e) for e in c["voice"]],
                  "age_map": age_map, "validation_ids_held_out": True}
            if rid not in done:
                record({"run": rid, "setting": name, "value": json.dumps(value), "seed": seed,
                        **evaluate(t, ck, ck_path)})
            for (n, x), sid in zip(variants(sweep, "score"), score_ids):
                if sid not in done:
                    record({"run": sid, "setting": n, "value": json.dumps(x), "seed": seed,
                            **evaluate(t, {**ck, "config": variant_config(c, n, x)}, ck_path)})
            del model
            torch.cuda.empty_cache()
    ck_path.unlink(missing_ok=True)
    summarize(read_runs(runs_p), sweep)


def read_runs(p) -> pd.DataFrame:
    return pd.read_csv(p, dtype={"value": str})


def summarize(r: pd.DataFrame, sweep: dict) -> None:
    from fvmatch import train as T

    cfg = T.load_config()
    base = r[r.setting == BASE].set_index("seed")
    rows = []
    for v in sweep.get("train", []) + sweep.get("score", []):
        name = "+".join(v["keys"])
        own = setting(cfg, v["keys"][0])
        for value in sorted(set(v["values"]) | {own}):
            x = base if value == own else r[(r.setting == name) & (r.value == json.dumps(value))].set_index("seed")
            if x.empty:
                continue
            d = x["mean"] - base["mean"].reindex(x.index)
            rows.append({"setting": name, "value": value, "system": value == own, "seeds": len(x),
                         "no_gender": x.no_gender.mean(), "gender": x.gender.mean(), "mean": x["mean"].mean(),
                         "std": x["mean"].std(ddof=1) if len(x) > 1 else np.nan, "diff_to_system": d.mean()})
    s = pd.DataFrame(rows)
    p = paths.work() / "sweep" / "summary.csv"
    s.round({c: 3 for c in ["no_gender", "gender", "mean", "std", "diff_to_system"]}).to_csv(p, index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string(index=False))
    print(f"wrote {p}")


def _num(v) -> str:
    return f"{v:g}"


def latex(s: pd.DataFrame, r: pd.DataFrame, sweep: dict) -> str:
    """Two LaTeX tables: (1) per setting the system's value and the values listed under table.rows, with the mean
    validation EER over seeds; (2) the parts listed under table.removed, with the change of the EER and the number of
    seeds on which removing the part made the EER worse."""
    from fvmatch import train as T

    cfg = T.load_config()

    def mean(name: str, value) -> float:
        x = s[(s.setting == name) & np.isclose(s.value.astype(float), float(value))]
        if x.empty:
            raise KeyError(f"{name}={value} is not in the summary; run the sweep first")
        return float(x["mean"].iloc[0])

    base = s[s.system].iloc[0]
    rows = []
    for v in sweep["table"]["rows"]:
        name, own = "+".join(v["keys"]), setting(cfg, v["keys"][0])
        cells = [(_num(x), mean(name, x), x == own) for x in sorted(set(v["values"]) | {own})]
        if len(cells) != 3:
            raise ValueError(f"{name}: a row shows the system's value and two others")
        rows.append(v["label"] + " & " + " & ".join(
            (r"\textbf{%s}: \textbf{%.2f}" if b else "%s: %.2f") % (x, e) for x, e, b in cells) + r" \\")
    b = r[r.setting == BASE].set_index("seed")["mean"]
    removed = []
    for v in sweep["table"]["removed"]:
        name = "+".join(v["keys"])
        x = r[(r.setting == name) & (r.value == json.dumps(v["value"]))].set_index("seed")["mean"]
        d = x - b.reindex(x.index)
        removed.append(r"%s & %.2f & %+.2f & %d of %d \\" % (v["label"], x.mean(), d.mean(), (d > 0).sum(), len(d)))
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Validation EER (\%%) across candidate hyperparameter settings (mean of the two tracks and of seeds 0, 1, 2; "
        r"selected configuration in bold, %.2f, seed std %.2f). Data weights are the group weights of the "
        r"configuration before normalisation.}" % (base["mean"], base["std"]),
        r"\label{tab:sens}", r"\centering", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llll}", r"\toprule",
        r"Setting & \multicolumn{3}{c}{value: EER} \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", "",
        r"\begin{table}[t]",
        r"\caption{Validation EER (\%) when one part is removed (mean of seeds 0, 1, 2), change against the "
        r"submitted configuration, and the number of seeds on which the EER got worse.}",
        r"\label{tab:abl}", r"\centering", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrr}", r"\toprule",
        r"Removed & EER & change & worse \\", r"\midrule", *removed, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", ""])


if __name__ == "__main__":
    main()
