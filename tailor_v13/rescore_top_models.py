"""Batch rescore top model checkpoints on Eval using optimal inference cues.
Saves predictions to tailor_v13/rescored_eval_sims/<tag>.npy for instant, lossless ensembling.
"""
import glob
import os
import sys
from pathlib import Path
import yaml
import torch
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from tv1 import data as D
from tv1 import score as S
from tv1 import split as SP
from tv1 import estimate as E
from tv1.train import project
from tv2 import evallists as EL
from tv2.system import load_model, snapshot

REPO = Path(__file__).resolve().parents[1]
OUT_SIMS = REPO / "tailor_v13" / "rescored_eval_sims"
OUT_SIMS.mkdir(parents=True, exist_ok=True)
OUT_ZIPS = REPO / "subs" / "eval" / "all"

class LazyX:
    def __init__(self, rows: pd.DataFrame, encoders: list[str]):
        self.rows, self.enc = rows.reset_index(drop=True), encoders
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        idx = np.asarray(idx)
        sub = self.rows.iloc[idx]
        out = None
        for src, g in sub.groupby("source", sort=False):
            f = D.features(src, self.enc, g.sha1.to_numpy()).astype(np.float32)
            if out is None:
                out = np.zeros((len(idx), f.shape[1]), np.float32)
            out[np.flatnonzero((sub.source == src).to_numpy())] = f
        return out

ev = EL.pairs("eval")
labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
m_ev = ev.merge(labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")

cell_subsets = {}
for (tr, la), g in m_ev.groupby(["track", "lang"]):
    cell_subsets[(tr, la)] = (g.index.to_numpy(), g.label.to_numpy())

def calc_eer(y, sim):
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

def eval_sim(sim_vals):
    eers = {}
    for (tr, la), (idx, lab) in cell_subsets.items():
        eers[(tr, la)] = 100 * calc_eer(lab, sim_vals[idx])
    cells = [eers[("no_gender", "English")], eers[("no_gender", "Bangla")], eers[("gender", "English")], eers[("gender", "Bangla")]]
    return float(np.mean(cells)), eers

# Optimal inference configuration
OPTIMAL_CFG = {
    "degender": [],
    "gender_agree": {"w": 0.09, "tracks": ["no_gender"]},
    "age_agree": {"w": {"no_gender": 0.06, "gender": 0.0}}
}

# Cache for eval features per encoder combination
FEAT_CACHE = {}

def get_eval_features(encoders, modality):
    key = (modality, tuple(encoders))
    if key not in FEAT_CACHE:
        u = ev.face_sha1.unique() if modality == "face" else ev.voice_sha1.unique()
        FEAT_CACHE[key] = (pd.Index(u), D.features("lists_eval", encoders, u).astype(np.float32))
    return FEAT_CACHE[key]

def rescore_run(run_dir: str | Path, tag: str = None) -> tuple[float, dict, np.ndarray]:
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    tag = tag or cfg.get("name", run_dir.name)
    save_path = OUT_SIMS / f"{tag}.npy"

    if save_path.exists():
        mean_sim = np.load(save_path)
        score, per = eval_sim(mean_sim)
        return score, per, mean_sim

    fe, ve = list(cfg["face"]), list(cfg["voice"])
    fidx, efx = get_eval_features(fe, "face")
    vidx, evx = get_eval_features(ve, "voice")

    es = []
    with snapshot(cfg.get("rows_snapshot")):
        fb = D.Bank(LazyX(D.rows_table("face"), fe), D.rows_table("face"))
        vb = D.Bank(LazyX(D.rows_table("voice"), ve), D.rows_table("voice"))
        held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
        for ck in sorted(glob.glob(f"{run_dir}/models/seed*.pt")):
            ckpt = torch.load(ck, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            sc = S.Scorer(OPTIMAL_CFG, model, fb, vb, pd.Index(ckpt["id_index"]), held)
            es.append(sc.dev(ev, fidx, project(model.face, efx), vidx, project(model.voice, evx), source="lists_eval").to_numpy())

    mean_sim = np.mean(es, axis=0)
    np.save(save_path, mean_sim)
    score, per = eval_sim(mean_sim)
    print(f"Rescored [{tag}]: {score:.4f}% | Cells: { {k: round(v, 2) for k, v in per.items()} }")
    return score, per, mean_sim

