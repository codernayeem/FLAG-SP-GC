"""P0.4 INSTRUMENT: voice-voice and face-face identity EER on the eval inputs (identity = estimator cluster ids: a
voice's identity = its cluster's linked face cluster vf, a face's = fc). Same-gender pairs only (gender by the
face cluster's MiVOLO p_male), within English, within Bangla and across. Raw encoders and the trained voice towers
(mean over k1-k4 x 3 seeds of the L2 tower embedding)."""
import glob
import sys

import numpy as np
import pandas as pd
import torch
import yaml

import read as R
from tv1 import data as D
from tv1.train import project
from tv2.system import load_model


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def units():
    e = R.ev()
    v = e.groupby("voice_sha1").agg(lang=("lang", "first"), vf=("vf", "first")).reset_index()
    f = e.groupby("face_sha1").agg(fc=("fc", "first")).reset_index()
    male = e.groupby("fc").fpm.mean() > 0.5
    v["male"] = male.reindex(v.vf).to_numpy()
    f["male"] = male.reindex(f.fc).to_numpy()
    return v, f


def ver(x, ident, male, ma, mb):
    s = l2(x[ma]) @ l2(x[mb]).T
    same = ident[ma][:, None] == ident[mb][None, :]
    sg = male[ma][:, None] == male[mb][None, :]
    keep = sg.copy()
    if ma is mb or np.array_equal(ma, mb):
        keep &= ~np.eye(len(s), dtype=bool)
    return R.eer(same[keep].astype(int), s[keep])


def voice_rows(name, x, v):
    en, bn = (v.lang == "English").to_numpy(), (v.lang == "Bangla").to_numpy()
    ident, male = v.vf.to_numpy(), v.male.to_numpy()
    return {"what": name, "en-en": ver(x, ident, male, en, en), "bn-bn": ver(x, ident, male, bn, bn),
            "en-bn": ver(x, ident, male, en, bn)}


def tower_voice(member, v):
    member = R.full_name(member)
    zs = []
    for k in (1, 2, 3, 4):
        d = R.F.run_dir(f"{member}_k{k}")
        cfg = yaml.safe_load(open(d / "config.yaml"))
        vx = D.features("lists_eval", list(cfg["voice"]), v.voice_sha1.to_numpy()).astype(np.float32)
        for ck in sorted(glob.glob(f"{d}/models/seed*.pt")):
            m = load_model(torch.load(ck, map_location="cpu", weights_only=False))
            with torch.no_grad():
                zs.append(project(m.voice, vx))
    return np.mean(zs, 0)


if __name__ == "__main__":
    v, f = units()
    rows = []
    for enc in ["wespeaker_r293", "ecapa_sb", "wespeaker_r34", "vb2_samr100ft", "aud24_l12", "aud24_l6", "aud24_l18",
                "audemo_l6"]:
        rows.append(voice_rows(enc, D.features("lists_eval", [enc], v.voice_sha1.to_numpy()).astype(np.float32), v))
    for m in sys.argv[1:]:
        rows.append(voice_rows(f"tower {m}", tower_voice(m, v), v))
    df = pd.DataFrame(rows).round(2)
    print(df.to_string(index=False))
    df.to_csv(R.HERE / "unimodal.csv", index=False)
