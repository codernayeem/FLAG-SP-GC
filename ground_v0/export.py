"""Freeze a dev pseudo ground truth into ground_truth_v0/new/ (labels.csv + meta.json; README and the evaluator are
written by hand). Run after `python -m ground_v0.pipe --set dev --name <name> --cfg <cfg>` and the back-test.

python -m ground_v0.export m3_k50 '{"k_face":50,"k_voice":50,"assign":"both","w_sim":0,"tie":0}'
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

from ground_v0 import common as C
from ground_v0 import pipe as P
from tv1 import data as D

DEST = C.REPO / "ground_truth_v0" / "new"


def main(name: str, cfg_json: str) -> None:
    cfg = {**P.DEFAULT, **json.loads(cfg_json)}
    lab = pd.read_parquet(C.OUT / f"dev_{name}_labels.parquet")
    order = C.dev_set()[["pair_id", "track", "lang", "row_in_list"]]
    out = order.merge(lab[["pair_id", "track", "score", "label"]], on=["pair_id", "track"], validate="1:1")
    out = out.sort_values(["track", "lang", "row_in_list"]).rename(columns={"score": "link"})
    DEST.mkdir(parents=True, exist_ok=True)
    out[["pair_id", "track", "lang", "label", "link"]].to_csv(DEST / "labels.csv", index=False)
    bt = pd.read_csv(C.OUT / f"backtest_{name}.csv")
    enc = {}
    for e in [*cfg["face_enc"], *cfg["voice_enc"]]:
        for kind in ("face", "fgen", "fgen2", "fgen3", "fgen4", "voice", "vgen", "vgen2", "vgen3", "vgen4", "vgen5", "vgen6"):
            p = D.FEAT / "challenge" / f"encoders_meta_{kind}.json"
            if p.exists():
                m = json.loads(p.read_text())
                if e in m:
                    enc[e] = m[e].get("checkpoint", "")
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.REPO).stdout.strip()
    meta = {
        "name": f"ground-v0 {name}",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": "branch ground-v0, ground_v0/pipe.py (run: python -m ground_v0.pipe --set dev --name <name> --cfg <cfg>)",
        "code_parent_commit": git,
        "config": cfg,
        "encoders": enc,
        "labels_sha256": hashlib.sha256((DEST / "labels.csv").read_bytes()).hexdigest(),
        "positives_per_cell": out.groupby(["track", "lang"]).label.mean().round(4).rename(lambda x: x).to_dict(),
        "backtest": {"submissions": bt["sub"].tolist(),
                     "mae_overall": round(float((bt["new:overall"] - bt["real:overall"]).abs().mean()), 3),
                     "bias_overall": round(float((bt["new:overall"] - bt["real:overall"]).mean()), 3)},
    }
    meta["positives_per_cell"] = {f"{t}/{lang}": v for (t, lang), v in meta["positives_per_cell"].items()}
    (DEST / "meta.json").write_text(json.dumps(meta, indent=1))
    bt.to_csv(DEST / "backtest.csv", index=False)
    print(f"wrote {DEST.relative_to(C.REPO)}: labels.csv ({len(out)} pairs), meta.json, backtest.csv")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
