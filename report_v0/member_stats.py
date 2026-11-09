"""Layer shapes and parameter counts of the 16 p032 members (frozen system, seed checkpoints). CPU only.
CUDA_VISIBLE_DEVICES="" .venv/bin/python report_v0/member_stats.py
"""
import json
from pathlib import Path

import pandas as pd
import torch

SYS = Path(__file__).resolve().parents[1] / "tailor_data/systems/p032_fam8_pg_s6_flip_conf"
sysj = json.loads((SYS / "system.json").read_text())
rows = []
for name, m in sysj["members"].items():
    seeds = sorted(int(f[4:-3]) for f in m["files"] if f.endswith(".pt"))
    sd = torch.load(SYS / "members" / name / f"seed{seeds[0]}.pt", map_location="cpu", weights_only=False)
    sd = sd["state"]
    if not isinstance(sd, dict) or not any("face" in k for k in sd):
        print(name, type(sd), list(sd)[:10]); break
    shapes = {k: tuple(v.shape) for k, v in sd.items()}
    def n(prefix, trainable=True):
        return sum(v.numel() for k, v in sd.items() if k.startswith(prefix) and not k.split(".")[-1].startswith(("m", "p", "running", "num")) )
    lin = {k: s for k, s in shapes.items() if k.endswith("weight") and len(s) == 2 and k.startswith(("face", "voice"))}
    rows.append({"member": name, "seeds": ",".join(map(str, seeds)), "face": "+".join(m["face"]),
                 "face_layers": " ".join(f"{s[1]}->{s[0]}" for k, s in lin.items() if k.startswith("face")),
                 "voice_layers": " ".join(f"{s[1]}->{s[0]}" for k, s in lin.items() if k.startswith("voice")),
                 "face_params": n("face."), "voice_params": n("voice."),
                 "other": {k: s for k, s in shapes.items() if not k.startswith(("face", "voice"))}})
if rows:
    print(json.dumps({k: str(v) for k, v in shapes.items()}, indent=0)[:1500])
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(rows).drop(columns="other").to_string(index=False))
    print(rows[0]["other"])
