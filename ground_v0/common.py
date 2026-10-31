"""Shared loaders for ground-v0: list sets, encoder features, shared-space (tower) embeddings, gender, scoring.

A LIST SET is one DataFrame of trials over the 4 cells: pair_id, track (no_gender|gender), lang (English|Bangla;
on mirror sets "Bangla" = the unheard language), face_src, face_sha1, voice_src, voice_sha1, and on labelled sets
label (1 same, 0 not) + face_id / voice_id. Dev: face_src = voice_src = "challenge", no label.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flag.metrics import eer
from tv1 import data as D
from tv1.train import project
from tv2.system import load_model

REPO = D.REPO
OUT = REPO / "tailor_data" / "work" / "ground_v0"
SUBS = REPO / "subs_ground"
CELLS = [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English"), ("gender", "Bangla")]

FACE_ID = ("arcface_r100", "adaface_ir101", "pe_core_g14", "facenet")
VOICE_ID = ("wespeaker_r293", "redimnet2_b6", "vb2_samr100ft", "ecapa2")
# shared face-voice space: the 8 HOLDOUT members of p026 (fam8_peg; trained without the CV held-out identities, so the
# mirror identities are unseen; dev identities are unseen by every model)
TOWER_RUNS = [
    "tailor_v6/runs/20261025T130341Z_p2r1_fn_r100_clip_l12_e_s2",
    "tailor_v6/runs/20261025T130531Z_p2r1_fn_r100_fc7_clip_l12_e_s2",
    "tailor_v6/runs/20261025T130833Z_p2r1_mlp_l12_e_s2",
    "tailor_v6/runs/20261025T131108Z_p2r1_fn_farl_cliph_l12_e_s2",
    "tailor_v7/runs/20261030T004726Z_p2r1_fn_r100_clip_l12_g_peg",
    "tailor_v7/runs/20261030T004914Z_p2r1_fn_r100_fc7_clip_l12_g_peg",
    "tailor_v7/runs/20261030T005603Z_p2r1_mlp_l12_g_peg",
    "tailor_v7/runs/20261030T010223Z_p2r1_fn_farl_cliph_l12_g_peg",
]


def dev_set() -> pd.DataFrame:
    d = D.dev_pairs()
    return pd.DataFrame({"pair_id": d.pair_id, "track": d.track, "lang": d.lang, "row_in_list": d.row_in_list,
                         "face_src": "challenge", "face_sha1": d.face_sha1,
                         "voice_src": "challenge", "voice_sha1": d.voice_sha1})


def units(ls: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Unique (src, sha1) items of one modality in a list set; `lang` = the list languages the item occurs in."""
    s, h = f"{modality}_src", f"{modality}_sha1"
    u = ls.groupby([s, h], sort=True).lang.agg(lambda x: "+".join(sorted(set(x)))).reset_index()
    return u.rename(columns={s: "src", h: "sha1"})


def features(u: pd.DataFrame, encoders: tuple[str, ...]) -> np.ndarray:
    """Concatenated L2 encoder blocks (tv1.data.features) for items from several sources, in the order of u."""
    x = None
    for src, sub in u.groupby("src", sort=False):
        f = D.features(src, list(encoders), sub.sha1.to_numpy()).astype(np.float32)
        if x is None:
            x = np.zeros((len(u), f.shape[1]), np.float32)
        x[np.flatnonzero((u.src == src).to_numpy())] = f
    return x


_MODELS: dict = {}


def towers(u: pd.DataFrame, modality: str, runs: list[str] = TOWER_RUNS) -> np.ndarray:
    """Shared-space embedding: concat over members x seeds of L2 tower outputs / sqrt(n), so a face-voice dot
    product is the mean member cosine (the p026 similarity without attribute cues)."""
    import yaml

    parts = []
    for run in runs:
        rd = REPO / run
        cfg = yaml.safe_load((rd / "config.yaml").read_text())
        x = features(u, tuple(cfg[modality]))
        for ck in sorted((rd / "models").glob("seed*.pt")):
            key = str(ck)
            if key not in _MODELS:
                _MODELS[key] = load_model(torch.load(ck, map_location="cpu", weights_only=False))
            m = _MODELS[key]
            with torch.no_grad():
                z = project(m.face if modality == "face" else m.voice, x)
            parts.append(z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8))
    return np.concatenate(parts, 1) / np.sqrt(len(parts))


def p_male(u: pd.DataFrame, modality: str) -> np.ndarray:
    return D.p_male(modality, u.src.to_numpy(), u.sha1.to_numpy())


def cached(name: str, fn):
    """np.save cache under OUT/cache (feature blocks are deterministic functions of the unit table)."""
    p = OUT / "cache" / f"{name}.npy"
    if p.exists():
        return np.load(p)
    x = fn()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, x)
    return x


# ---------------------------------------------------------------- evaluation


def mirror_eers(ls: pd.DataFrame, sim: np.ndarray) -> dict[str, float]:
    """Per-cell EER (%) of similarities against the mirror labels + overall mean."""
    out = {}
    for t, lang in CELLS:
        m = ((ls.track == t) & (ls.lang == lang)).to_numpy()
        out[f"{t}/{lang}"] = 100 * eer(ls.label.to_numpy()[m], sim[m])
    out["overall"] = float(np.mean(list(out.values())))
    return out


def write_dev_zip(ls: pd.DataFrame, sim: np.ndarray, name: str) -> Path:
    """Dev similarities -> zip in the standard format (flag.submit applies SCORE_SIGN). Local analysis only."""
    from flag.submit import write_zip

    s = pd.Series(sim, index=ls.pair_id.to_numpy())
    scores, order = {}, {}
    for t, lang in CELLS:
        m = ((ls.track == t) & (ls.lang == lang)).to_numpy()
        sub = ls[m].sort_values("row_in_list")
        order[(t, lang)] = sub.pair_id.tolist()
        scores[(t, lang)] = s[m]
    return write_zip(scores, SUBS / f"gv0_{name}.zip", order)


def estimator(zip_path: Path) -> dict[str, float]:
    """The old pseudo ground truth as a black box (evaluate_submission.py --polarity distance): per-cell EER."""
    r = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "ground_truth_estimator/evaluate_submission.py"),
                        str(zip_path), "--polarity", "distance"], capture_output=True, text=True, cwd=REPO)
    txt = r.stdout
    out = {}
    for t, lang in CELLS:
        m = re.search(rf"^{t}\s+{lang}\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", txt, re.M)
        if m:
            out[f"{t}/{lang}"] = float(m.group(1))
    m = re.search(r"OVERALL:.*\(([0-9.]+)%\)", txt)
    if m:
        out["overall"] = float(m.group(1))
    if len(out) < 5:
        out["raw"] = txt[-1500:]
    return out
