"""Evaluate any trained checkpoint directory on Eval ground truth and export predictions."""
import os
import sys
import glob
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
OUT_DIR = REPO / "subs" / "eval" / "all"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    # order: no_gender English, no_gender Bangla, gender English, gender Bangla
    cells = [eers[("no_gender", "English")], eers[("no_gender", "Bangla")], eers[("gender", "English")], eers[("gender", "Bangla")]]
    return float(np.mean(cells)), eers

def evaluate_run(run_dir: str | Path, tag: str = None, c_cfg_override: dict = None, write_zip: bool = True):
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    tag = tag or cfg.get("name", run_dir.name)
    fe, ve = list(cfg["face"]), list(cfg["voice"])

    efu, evu = ev.face_sha1.unique(), ev.voice_sha1.unique()
    efx = D.features("lists_eval", fe, efu).astype(np.float32)
    evx = D.features("lists_eval", ve, evu).astype(np.float32)

    # Inference config
    c_cfg = c_cfg_override if c_cfg_override is not None else {
        "degender": [],  # optimal eval setting
        "gender_agree": {"w": 0.09, "tracks": ["no_gender"]},
        "age_agree": {"w": {"no_gender": 0.06, "gender": 0.0}}
    }

    es = []
    with snapshot(cfg.get("rows_snapshot")):
        fb = D.Bank(LazyX(D.rows_table("face"), fe), D.rows_table("face"))
        vb = D.Bank(LazyX(D.rows_table("voice"), ve), D.rows_table("voice"))
        held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
        for ck in sorted(glob.glob(f"{run_dir}/models/seed*.pt")):
            ckpt = torch.load(ck, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            sc = S.Scorer(c_cfg, model, fb, vb, pd.Index(ckpt["id_index"]), held)
            es.append(sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu), project(model.voice, evx), source="lists_eval").to_numpy())

    mean_sim = np.mean(es, axis=0)
    np.save(run_dir / "eval_sims.npy", mean_sim)

    score, per = eval_sim(mean_sim)
    print(f"[{tag}] Overall EER: {score:.4f}%")
    for k, v in per.items():
        print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

    if write_zip:
        out_zip = OUT_DIR / f"run__{tag}.zip"
        E.write_dev_zip(pd.Series(mean_sim, index=ev.index), ev, out_zip)
        print(f"   Wrote submission zip to: {out_zip}")

    return score, per, mean_sim

if __name__ == "__main__":
    r_dir = sys.argv[1] if len(sys.argv) > 1 else "tailor_v7/runs/20261112T045540Z_p2r1_fn_farl_cliph_l12_g_pemg_al618_emo6_nce_k3"
    evaluate_run(r_dir)

