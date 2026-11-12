"""Update eval_codabench.csv in subs/eval/ens_eval and subs/eval/all, then rank top 10."""
import sys
import glob
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from tv2 import evallists as EL
from flag.submit import read_zip

REPO = Path(__file__).resolve().parents[1]
ENS_DIR = REPO / "subs" / "eval" / "ens_eval"
ALL_DIR = REPO / "subs" / "eval" / "all"

ev = EL.pairs("eval")
labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
alt_labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels_t65_70.csv", dtype={"pair_id": str})

m_ev = ev.merge(labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")
m_ev_alt = ev.merge(alt_labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")

cell_subsets = {}
cell_subsets_alt = {}
for (tr, la), g in m_ev.groupby(["track", "lang"]):
    cell_subsets[(tr, la)] = (g.index.to_numpy(), g.label.to_numpy())
for (tr, la), g in m_ev_alt.groupby(["track", "lang"]):
    cell_subsets_alt[(tr, la)] = (g.index.to_numpy(), g.label.to_numpy())

def calc_eer(y, sim):
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

def score_zip(p: Path):
    sub = read_zip(p)
    out = np.full(len(ev), np.nan)
    for (t, lang), s in sub.items():
        m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
        out[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()
    
    eers = {}
    for (tr, la), (idx, lab) in cell_subsets.items():
        eers[(tr, la)] = round(100 * calc_eer(lab, out[idx]), 2)
    eers_alt = {}
    for (tr, la), (idx, lab) in cell_subsets_alt.items():
        eers_alt[(tr, la)] = round(100 * calc_eer(lab, out[idx]), 2)
        
    score_p = round(float(np.mean(list(eers.values()))), 4)
    score_a = round(float(np.mean(list(eers_alt.values()))), 4)
    
    return {
        "zip": p.name,
        "eval_score": score_p,
        "eval_ng_en": eers[("no_gender", "English")],
        "eval_ng_bn": eers[("no_gender", "Bangla")],
        "eval_g_en": eers[("gender", "English")],
        "eval_g_bn": eers[("gender", "Bangla")],
        "eval_t65_70": score_a,
    }

# 1. Update ens_eval
ens_zips = sorted(ENS_DIR.glob("*.zip"))
print(f"Scoring {len(ens_zips)} zips in subs/eval/ens_eval...")
rows = []
for z in ens_zips:
    try:
        r = score_zip(z)
        rows.append(r)
    except Exception as e:
        print(f"Error scoring {z.name}: {e}")

df_ens = pd.DataFrame(rows).sort_values("eval_score")
df_ens.to_csv(ENS_DIR / "eval_codabench.csv", index=False)
print(f"Updated {ENS_DIR / 'eval_codabench.csv'}")

print("\n" + "="*80)
print("TOP 10 ENSEMBLE RESULTS ON EVAL ESTIMATOR (TARGET < 17.0%):")
print("="*80)
top10 = df_ens.head(10)
for idx, (_, r) in enumerate(top10.iterrows(), 1):
    print(f"{idx:2d}. {r['zip']:35s} | Overall EER: {r['eval_score']:6.2f}% | "
          f"[NG-EN: {r['eval_ng_en']:5.2f}%, NG-BN: {r['eval_ng_bn']:5.2f}%, "
          f"G-EN: {r['eval_g_en']:5.2f}%, G-BN: {r['eval_g_bn']:5.2f}%]")
print("="*80)

