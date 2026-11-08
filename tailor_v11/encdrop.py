"""tailor_v11 pruning study, phase 2 (2026-11-04, USER "Do extensive pruning test. Get some real insights"):
leave-one-ENCODER-out with retraining. Fixed before any result:
  pool    the 4 g_pemg configs of p031 (4 head kinds; together they hold every p031 encoder except pe_core_g14, whose
          role phase 1 measures as the g_peg variant drop), seeds 0-2, holdout + full runs, scored with face flip
  drop e  every config holding encoder e is retrained without it (`<kind>_g_pemg_no_<e>`, tv2.run, same config
          otherwise); configs without e keep their original runs; family = equal mean of the 4 configs
  ref     the same 4 configs, seeds 0-2 (`<kind>_g_pemg_flipb`); noise floor = the same family with seeds 3-5
          (`<kind>_g_pemg_s345_flipb`) minus ref
  read    holdout CV, new dev estimator (NOT CodaBench) on holdout-run and full-run sims, 4 full-run cells
A drop whose change is inside the noise floor on both estimator readings = the encoder adds nothing measurable here.

  cleanup ENC    delete the bank cache files built for this drop (USER 2026-11-05: banks filled C: twice), only those
                 named by the drop configs and used by no frozen system (tv1.cachetool), never p031's
  score NAME...  flip-scored twins `<NAME>_flipb` (tailor_v10/flip_score.score_member)
  eval           tailor_v11/runs/encdrop.csv (whatever drops are complete)
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/encdrop.py CMD
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
FACE = ["facenet", "arcface_r100", "vggface_fc7", "clip_vitl14", "pe_core_l14", "metaclip2_g14", "farl_b16", "clip_vith14"]
VOICE = ["wespeaker_r293", "ecapa_sb", "wespeaker_r34", "aud24_l12", "vb2_samr100ft"]
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]


def cfg(kind: str, full: bool = False) -> dict:
    from tv2.family import run_dir

    return yaml.safe_load((run_dir(f"{kind}_g_pemg{'_full' if full else ''}") / "config.yaml").read_text())


def holders(enc: str) -> list[str]:
    side = "face" if enc in FACE else "voice"
    return [k for k in SD.KINDS if enc in cfg(k)[side]]


def score() -> None:
    import flip_score as FS

    from tv1 import split as SP
    from tv2.family import member_snapshot
    from tv2.run import ROOT
    from tv2.system import snapshot

    names = sys.argv[2:]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        fr = D.rows_table("face")
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        tta_rows = np.unique(trials.face[m])
        for n in names:
            if sorted((ROOT / "runs").glob(f"*_{n}_flipb/result.json")):
                print(f"{n}: done already", flush=True)
                continue
            FS.score_member(n, trials, held, pairs, fr, tta_rows, "_flipb")
    print("DONE", flush=True)


def cleanup() -> None:
    from tv1.cachetool import uses
    from tv1.data import CACHE

    e = sys.argv[2]
    used = uses()
    side = "face" if e in FACE else "voice"
    for k in holders(e):
        f = CACHE / f"{side}__{'+'.join(x for x in cfg(k)[side] if x != e)}.npy"
        if not f.exists():
            continue
        if used.get(f.name):
            print(f"keep {f.name} (used by {sorted(used[f.name])})", flush=True)
            continue
        print(f"delete {f.name} ({f.stat().st_size / 1e9:.1f} GB)", flush=True)
        f.unlink()


def evaluate() -> None:
    import cues as C

    from tv1 import split as SP
    from tv1.run import cv_from_scores
    from tv2.family import mean_of, member_snapshot
    from tv2.run import ROOT
    from tv2.system import snapshot

    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    ref_h = [f"{k}_g_pemg_flipb" for k in SD.KINDS]
    with snapshot(member_snapshot(ref_h)):
        trials = SP.build_trials(SP.holdout_ids(0), 0)

    def read(hold, full) -> dict:
        cv, dh = mean_of(hold, None)
        _, df = mean_of(full, None)
        f = C.new_eer(df, pairs, lab)
        return {"cv": cv_from_scores(cv, trials)["cv_overall"], "hold": C.new_eer(dh, pairs, lab)["overall"],
                "full": f["overall"], **{c: f[c] for c in CELLS}}

    rows = [{"drop": "none (ref, seeds 0-2)", "retrained": 0, **read(ref_h, [f"{k}_g_pemg_full_flipb" for k in SD.KINDS])},
            {"drop": "none, seeds 3-5 (noise floor)", "retrained": 0,
             **read([f"{k}_g_pemg_s345_flipb" for k in SD.KINDS], [f"{k}_g_pemg_s345_full_flipb" for k in SD.KINDS])}]
    for e in FACE + VOICE:
        hk = holders(e)
        hold = [f"{k}_g_pemg_no_{e}_flipb" if k in hk else f"{k}_g_pemg_flipb" for k in SD.KINDS]
        full = [f"{k}_g_pemg_no_{e}_full_flipb" if k in hk else f"{k}_g_pemg_full_flipb" for k in SD.KINDS]
        if not all(sorted((ROOT / "runs").glob(f"*_{n}/result.json")) for n in hold + full):
            print(f"{e}: not complete, skipped", flush=True)
            continue
        rows.append({"drop": e, "retrained": len(hk), **read(hold, full)})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    ref = out.iloc[0]
    for x in ("cv", "hold", "full", *CELLS):
        out[f"d_{x}"] = out[x] - ref[x]
    out.to_csv(OUT / "encdrop.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["drop", "retrained", "cv", "hold", "full", "d_cv", "d_hold", "d_full", *[f"d_{c}" for c in CELLS]]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    {"score": score, "eval": evaluate, "cleanup": cleanup}[sys.argv[1]]()
