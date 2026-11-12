"""Update eval_codabench.csv in subs/eval/all with newly exported runs."""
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

csv_path = ALL_DIR / "eval_codabench.csv"
df_existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
existing_zips = set(df_existing["zip"]) if "zip" in df_existing else set()

all_zips = sorted(ALL_DIR.glob("*.zip"))
missing = [z for z in all_zips if z.name not in existing_zips]
print(f"{len(all_zips)} total zips in subs/eval/all; {len(missing)} need scoring...")

new_rows = []
for z in missing:
    try:
        r = score_zip(z)
        r["kind"] = "run_fold" if "_k" in z.name else "run"
        new_rows.append(r)
        print(f"Scored {z.name}: {r['eval_score']:.2f}%")
    except Exception as e:
        print(f"Error {z.name}: {e}")

if new_rows:
    df_new = pd.DataFrame(new_rows)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True).sort_values("eval_score")
    df_combined.to_csv(csv_path, index=False)
    print(f"Appended {len(new_rows)} rows to {csv_path}")
else:
    print("All zips already present in CSV.")

