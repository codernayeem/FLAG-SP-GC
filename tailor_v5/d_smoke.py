"""D smoke test (tailor_v5): every d_screen variant trains a few steps on the real banks, its checkpoint reloads through
tv2.system.load_model with identical outputs, and one fusion variant goes through the full scoring path (CV + dev).
Runs before the screen in sweeps/chain_d.sh; exit code 1 on the first failure.

TV_ROOT=tailor_v5 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src python tailor_v5/d_smoke.py [variant ...]
"""

from __future__ import annotations

import copy
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml
from tv1 import data as D
from tv1 import split as SP
from tv1.run import set_key
from tv2.run import sims
from tv2.system import load_model, snapshot
from tv2.train import fit

ROOT = Path(__file__).resolve().parent
FULL_PATH = {"d_attn"}  # variants also scored on CV + dev (sims), not only trained and reloaded


def config(base: dict, sets: list[str]) -> dict:
    cfg = copy.deepcopy(base)
    for kv in sets:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    cfg["train"].update({"steps": 12, "batch": 64, "warmup": 2})
    cfg["seeds"] = 1
    return cfg


def main(only: list[str]) -> int:
    sw = yaml.safe_load((ROOT / "sweeps" / "d_screen.yaml").read_text())
    base = yaml.safe_load((D.REPO / sw["heads"]["a"]).read_text())
    runs = [r for r in sw["runs"] if not only or r["name"] in only]
    cfg0 = config(base, runs[0]["set"])
    failed = []
    with snapshot(cfg0.get("rows_snapshot")):
        fbank, vbank = D.bank("face", tuple(cfg0["face"])), D.bank("voice", tuple(cfg0["voice"]))
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        x_f = torch.as_tensor(np.asarray(fbank.x[:256]), dtype=torch.float32)
        x_v = torch.as_tensor(np.asarray(vbank.x[:256]), dtype=torch.float32)
        for r in runs:
            t0 = time.time()
            try:
                cfg = config(base, r["set"])
                assert (cfg["face"], cfg["voice"]) == (cfg0["face"], cfg0["voice"]), "smoke assumes one bank"
                model, id_index = fit(cfg, fbank, vbank, held, 0, log=lambda *_: None)
                ck = {"state": {k: v.cpu() for k, v in model.state_dict().items()}, "cfg": cfg, "seed": 0,
                      "id_index": list(id_index)}
                m2 = load_model(ck)
                with torch.no_grad():
                    dev = next(model.parameters()).device
                    for a, b, x in ((model.face, m2.face, x_f), (model.voice, m2.voice, x_v)):
                        za, zb = a(x.to(dev)), b(x.to(dev))
                        assert torch.isfinite(za).all() and torch.allclose(za, zb, atol=1e-5), "reload differs"
                msg = ""
                if r["name"] in FULL_PATH:
                    c, d = sims(cfg, model, id_index, fbank, vbank, held, trials, pairs)
                    assert np.isfinite(c).all() and np.isfinite(d).all() and len(d) == len(pairs)
                    msg = f" (CV {len(c)} + dev {len(d)} scores)"
                print(f"ok   {r['name']}{msg} [{time.time() - t0:.0f}s]", flush=True)
                del model, m2
                torch.cuda.empty_cache()
            except Exception:  # report every failing variant, then fail
                failed.append(r["name"])
                print(f"FAIL {r['name']}\n{traceback.format_exc()}", flush=True)
    print(f"SMOKE {'FAILED: ' + ', '.join(failed) if failed else 'OK'} ({len(runs)} variants)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
