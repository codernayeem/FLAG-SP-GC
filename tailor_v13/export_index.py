"""tailor_v13 export step D: index.json / index.csv / README for subs/eval/all (every zip with info, dev estimator, CV,
real dev CodaBench where known, and two rankings: by CV and by dev estimator). No eval-set reading in here.

PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python tailor_v13/export_index.py
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
ALL = REPO / "subs" / "eval" / "all"
SYS_CV = {"p024_fam6_d1_siglip_full_ageall": 15.64, "p025_fam8_pe_mix": 15.44, "p026_fam8_peg": 15.30,
          "p027_fam12_g09_s6": 15.22, "p029_fam12_pemg_s6": 15.09, "p030_fam8_pg_s6": 15.17, "p031_fam8_pg_s6_flip": 15.16,
          "p032_fam8_pg_s6_flip_conf": 15.21, "cand_v13_p032half": 15.158, "cand_v13_mlpk": 14.945,
          "cand_v13_emo6": 15.093, "cand_v13_al618": 15.032, "p019_fam6_s1sp50_full": 16.69}
SYS_SUB = {"p016_fam6_l12_full": "p016", "p017_fam6_sa20_full": "p017", "p019_fam6_s1sp50_full": "p019",
           "p020_fam6_v4_5050_full": "p020", "p021_fam6_add100ft_full": "p021", "p024_fam6_d1_siglip_full_ageall": "p024",
           "p025_fam8_pe_mix": "p025", "p026_fam8_peg": "p026", "p027_fam12_g09_s6": "p027",
           "p028_fam12_g09_s6_agecon": "p028", "p029_fam12_pemg_s6": "p029", "p030_fam8_pg_s6": "p030",
           "p031_fam8_pg_s6_flip": "p031", "p032_fam8_pg_s6_flip_conf": "p032"}


def cv_map() -> dict:
    """holdout CV of every run that has one (all roots, with or without checkpoints), by run name."""
    out = {}
    for f in sorted(glob.glob(str(REPO / "tailor_v*/runs/*/result.json")) + glob.glob(str(REPO / "tailor_v7/x8/runs/*/result.json"))):
        d = os.path.dirname(f)
        try:
            cfg = yaml.safe_load(open(f"{d}/config.yaml"))
            res = json.load(open(f))
        except Exception:
            continue
        if not isinstance(cfg, dict) or not isinstance(res, dict):
            continue
        if cfg.get("holdout", True) is False or cfg.get("split_fold") or not res.get("cv_valid", True):
            continue
        cv = res.get("cv")
        cv = cv.get("cv_overall") if isinstance(cv, dict) else None
        if cv is not None:
            out[cfg.get("name", os.path.basename(d).split("_", 1)[1])] = float(cv)
    return out


def codabench() -> dict:
    led = pd.read_csv(REPO / "ledger.csv", dtype=str)
    cols = ["dev_no_gender_English", "dev_no_gender_Bangla", "dev_gender_English", "dev_gender_Bangla"]
    out = {}
    for r in led.itertuples():
        v = [pd.to_numeric(getattr(r, c), errors="coerce") for c in cols]
        if not any(np.isnan(v)):
            out[r.sub_id] = float(np.mean(v))
    return out


def main() -> None:
    cvs, cb = cv_map(), codabench()
    inv = pd.read_csv(REPO / "tailor_v13/runs/export_inventory.csv")
    runs = pd.read_csv(REPO / "tailor_v13/runs/export_runs.csv")
    sysx = pd.read_csv(REPO / "tailor_v13/runs/export_systems.csv")
    entries = []
    inv_by_dir = inv.set_index("run_dir")
    for r in runs.itertuples():
        if not isinstance(getattr(r, "eval_zip", None), str):
            continue
        i = inv_by_dir.loc[r.run_dir]
        kind = "run_full" if not i.holdout else ("run_fold" if not pd.isna(i.split_fold) else "run_holdout")
        if kind == "run_full":
            cv, src = cvs.get(i["name"].removesuffix("_full")), "holdout twin (same config without _full)"
        else:
            cv, src = (i.cv if i.cv_valid else None), ("own holdout CV" if kind == "run_holdout" else
                                                         f"own CV on FLAG fold {int(i.split_fold)} (not comparable to fold-0 CV)")
        entries.append({"zip": os.path.basename(r.eval_zip), "kind": kind, "name": i["name"], "run_dir": r.run_dir,
                        "face": i.face, "voice": i.voice, "score": json.loads(i.score), "face_flip": False,
                        "seeds": int(i.seeds), "dev_est": i.dev_est,
                        **{f"dev_est_{c}": i[f"dev_{c}"] for c in ("ng_en", "ng_bn", "g_en", "g_bn")},
                        "cv": None if cv is None or pd.isna(cv) else float(cv), "cv_source": src if cv is not None else None,
                        "dev_repro_maxdiff": r.dev_repro_maxdiff})
    for r in sysx.itertuples():
        if not isinstance(getattr(r, "eval_zip", None), str):
            continue
        if r.kind == "system":
            cv = SYS_CV.get(r.system)
            e = {"zip": os.path.basename(r.eval_zip), "kind": "system", "name": r.system, "n_members": int(r.n_members),
                 "cv": cv, "cv_source": "system holdout twin (tailor_v2/SYSTEMS.md, tailor_v12 kfold)" if cv else None,
                 "dev_codabench": cb.get(SYS_SUB.get(r.system, "")), "codabench_sub": SYS_SUB.get(r.system)}
        else:
            cv = cvs.get(str(r.member).removesuffix("_full"))
            e = {"zip": os.path.basename(r.eval_zip), "kind": "system_member", "name": r.member, "system": r.system,
                 "run_dir": r.run_dir, "face": r.face, "voice": r.voice,
                 "cv": cv, "cv_source": "holdout twin of the member run" if cv else None}
        e.update({"score_override": json.loads(r.score_override), "face_flip": bool(r.face_flip), "dev_est": r.dev_est,
                  **{f"dev_est_{c}": getattr(r, f"dev_{c}") for c in ("ng_en", "ng_bn", "g_en", "g_bn")}})
        entries.append(e)
    df = pd.DataFrame(entries)
    df["rank_dev_est"] = df.dev_est.rank(method="min").astype(int)
    comparable = df.cv.where(df.kind != "run_fold")  # fold runs carry their own fold's CV: not comparable
    df["rank_cv"] = comparable.rank(method="min")
    df = df.sort_values(["dev_est", "zip"]).reset_index(drop=True)
    meta = {"created": pd.Timestamp.now().isoformat(timespec="seconds"),
            "what": "eval-phase submission zips (CodaBench format, lower score = same person) for every frozen system, "
                    "every member as its system scores it, and every run head with checkpoints, all with dev estimator "
                    "< 18. Scores are computed pair by pair from fixed models and training-only statistics.",
            "dev_est": "ground-v0 dev estimator (ground_truth_v0/new), estimator not CodaBench",
            "cv": "holdout CV of the configuration (14 held FLAG ids + external held ids); fold runs carry their own "
                  "fold's CV, which is not comparable to fold-0 CV",
            "dev_codabench": "real dev CodaBench overall (ledger.csv), systems only",
            "counts": df.kind.value_counts().to_dict(),
            "ranking_by_cv": df[df.kind != "run_fold"].dropna(subset=["cv"]).sort_values(["cv", "dev_est"]).zip.tolist(),
            "ranking_by_dev_est": df.sort_values(["dev_est", "zip"]).zip.tolist(),
            "entries": json.loads(df.to_json(orient="records"))}
    (ALL / "index.json").write_text(json.dumps(meta, indent=1))
    df.to_csv(ALL / "index.csv", index=False)
    print(df.kind.value_counts().to_dict(), "zips:", len(df), "| on disk:", len(list(ALL.glob("*.zip"))))
    pd.set_option("display.width", 220)
    show = ["zip", "kind", "dev_est", "cv", "rank_dev_est", "rank_cv"]
    print("TOP 15 by dev est:"); print(df[show].head(15).to_string(index=False))
    print("TOP 15 by CV:"); print(df.dropna(subset=["rank_cv"]).sort_values("cv")[show].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
