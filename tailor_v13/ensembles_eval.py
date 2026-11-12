import sys, os, io, re, json, time, zipfile
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, "ground_truth_v0/eval")
from evaluate_submission import eer, CELLS
from tv2 import evallists as EL
from tv1 import estimate as E
from flag.submit import read_zip

REPO = Path(".").resolve()
ALL_DIR = REPO / "subs/eval/all"
ENS_EVAL_DIR = REPO / "dont_touch/ens_eval"
ENS_EVAL_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load labels
lab_primary = pd.read_csv("ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
lab_alt = pd.read_csv("ground_truth_v0/eval/labels_t65_70.csv", dtype={"pair_id": str})

cells_primary = {}
cells_alt = {}
for track, lang, cond in CELLS:
    cells_primary[(track, lang)] = lab_primary[(lab_primary.track == track) & (lab_primary.lang == lang)].set_index("pair_id")
    cells_alt[(track, lang)] = lab_alt[(lab_alt.track == track) & (lab_alt.lang == lang)].set_index("pair_id")

ev = EL.pairs("eval")

def zip_sims(path: Path, pairs: pd.DataFrame) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(pairs), np.nan)
    for (t, lang), s in sub.items():
        m = ((pairs.track == t) & (pairs.lang == lang)).to_numpy()
        out[m] = -s.reindex(pairs.pair_id[m].to_numpy()).to_numpy()
    assert not np.isnan(out).any(), path
    return out

# 2. Read eval_codabench_all.csv from dont_touch
df_all = pd.read_csv(REPO / "dont_touch/eval_codabench_all.csv")
print(f"Loaded {len(df_all)} entries from dont_touch/eval_codabench_all.csv")

# Preload eval sims for all 670 zips
print("Preloading eval similarities for all 670 entries...")
t0 = time.time()
sim_vectors = {}
for zname in df_all["zip"]:
    sim_vectors[zname] = zip_sims(ALL_DIR / zname, ev)
print(f"Preloaded {len(sim_vectors)} similarities in {round(time.time() - t0, 2)} s")

# Helper for scoring similarity array against primary & alt labels
def score_sim_vector(sim_vec: np.ndarray):
    sub_scores = {}
    for (t, lang), g in ev.assign(sim=sim_vec).groupby(["track", "lang"]):
        sub_scores[(t, lang)] = pd.Series(g.sim.to_numpy(), index=g.pair_id.to_numpy())
    
    out_p = []
    out_a = []
    for track, lang, cond in CELLS:
        lt_p = cells_primary[(track, lang)]
        lt_a = cells_alt[(track, lang)]
        s = sub_scores[(track, lang)]
        
        ep = 100 * eer(lt_p.label.to_numpy(), s.reindex(lt_p.index).to_numpy(np.float64))
        ea = 100 * eer(lt_a.label.to_numpy(), s.reindex(lt_a.index).to_numpy(np.float64))
        out_p.append(round(ep, 2))
        out_a.append(round(ea, 2))
        
    return {
        "eval_score": round(sum(out_p) / 4.0, 4),
        "eval_ng_en": out_p[0],
        "eval_ng_bn": out_p[1],
        "eval_g_en": out_p[2],
        "eval_g_bn": out_p[3],
        "eval_t65_70": round(sum(out_a) / 4.0, 4)
    }

# 3. Define ensemble candidates
heads = df_all[df_all.kind != "system"].sort_values(by=["eval_score", "zip"])["zip"].tolist()
systems = df_all[df_all.kind == "system"].sort_values(by=["eval_score", "zip"])["zip"].tolist()
all_items = df_all.sort_values(by=["eval_score", "zip"])["zip"].tolist()

ensembles = {}

# KS as in ensembles.py
KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128)
for k in KS:
    if k <= len(heads):
        ensembles[f"topeval{k}"] = heads[:k]
    if k <= len(all_items):
        ensembles[f"topeval_all{k}"] = all_items[:k]

for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20):
    if k <= len(systems):
        ensembles[f"topsys{k}"] = systems[:k]

# By kind: fold, member, full
fold_runs = df_all[df_all.kind == "run_fold"].sort_values(by=["eval_score", "zip"])["zip"].tolist()
for k in (2, 3, 4, 5, 8, 12, 16, 24, 32):
    if k <= len(fold_runs):
        ensembles[f"topeval_fold{k}"] = fold_runs[:k]

member_runs = df_all[df_all.kind == "system_member"].sort_values(by=["eval_score", "zip"])["zip"].tolist()
for k in (2, 3, 4, 5, 8, 12, 16, 24, 32):
    if k <= len(member_runs):
        ensembles[f"topeval_member{k}"] = member_runs[:k]

full_runs = df_all[df_all.kind == "run_full"].sort_values(by=["eval_score", "zip"])["zip"].tolist()
for k in (2, 3, 4, 5, 8, 12, 16, 24, 32):
    if k <= len(full_runs):
        ensembles[f"topeval_full{k}"] = full_runs[:k]

# Pools from ensembles.py
pool_heads = [r for r in df_all.itertuples() if r.kind != "system"]
ensembles["all_heads"] = [r.zip for r in pool_heads]
for kind in ("full", "holdout", "fold", "member"):
    m = [r.zip for r in df_all.itertuples() if (r.kind == f"run_{kind}" or (kind == "member" and r.kind == "system_member"))]
    if len(m) >= 2:
        ensembles[f"all_{kind}"] = m

for kname, pat in (("fn_r100_clip", "fn_r100_clip_l12"), ("fn_r100_fc7", "fn_r100_fc7_clip"), ("farl", "farl_cliph"),
                   ("mlp", "p2r1_mlp_l12"), ("mlpk", r"mlp(r100|fc7r|farl)")):
    m = [r.zip for r in pool_heads if re.search(pat, str(r.name))]
    if len(m) >= 2:
        ensembles[f"kind_{kname}"] = m

ensembles["face_peg"] = [r.zip for r in pool_heads if "pe_core_g14" in str(getattr(r, "face", ""))]
ensembles["face_pemg"] = [r.zip for r in pool_heads if "metaclip2_g14" in str(getattr(r, "face", ""))]
ensembles["p032_members_all_kinds"] = [r.zip for r in pool_heads if re.search(r"_(g_peg|g_pemg)(_s0|_s345)?(_g09)?(_full)?$", str(r.name))]

# Greedy forward selection
def run_greedy(start_cand, max_steps=20):
    sel = [start_cand]
    acc = sim_vectors[start_cand].copy()
    best_score = score_sim_vector(acc)["eval_score"]
    cands = [z for z in all_items if z != start_cand][:100]
    for step in range(max_steps):
        best_cand = None
        best_step_score = 999.0
        for c in cands:
            if c in sel:
                continue
            n = len(sel) + 1
            trial_vec = (acc + sim_vectors[c]) / n
            sc = score_sim_vector(trial_vec)["eval_score"]
            if sc < best_step_score:
                best_step_score = sc
                best_cand = c
        if best_step_score >= best_score - 1e-4:
            break
        sel.append(best_cand)
        acc += sim_vectors[best_cand]
        best_score = best_step_score
    return sel

for i, start_z in enumerate(heads[:5]):
    suffix = "" if i == 0 else f"_start{i+1}"
    ensembles[f"greedy_eval{suffix}"] = run_greedy(start_z)

print(f"Total ensemble configurations to generate: {len(ensembles)}")

# 4. Generate zips, score them, and compile rows
results = []
t0 = time.time()
for name, mem in sorted(ensembles.items()):
    assert len(mem) >= 2, f"Ensemble {name} has fewer than 2 members ({len(mem)})"
    zip_name = f"ens__{name}.zip"
    out_zip = ENS_EVAL_DIR / zip_name
    
    # Calculate ensemble similarity
    ens_sim = np.mean([sim_vectors[m] for m in mem], axis=0)
    
    # Write zip
    E.write_dev_zip(pd.Series(ens_sim, index=ev.index), ev, out_zip)
    
    # Score the ensemble
    sc_dict = score_sim_vector(ens_sim)
    
    row = {
        "zip": zip_name,
        "name": name,
        "n_members": len(mem),
        **sc_dict,
        "members": json.dumps(mem)
    }
    results.append(row)

print(f"Generated and scored {len(results)} ensemble zips in {round(time.time() - t0, 2)} s")

# 5. Sort by eval_score and rank
df_res = pd.DataFrame(results)
df_res = df_res.sort_values(by=["eval_score", "eval_t65_70", "zip"]).reset_index(drop=True)
df_res.insert(0, "rank", range(1, len(df_res) + 1))

# Save eval_codabench.csv in dont_touch/ens_eval/
cols_codabench = ["rank", "zip", "eval_score", "eval_ng_en", "eval_ng_bn", "eval_g_en", "eval_g_bn", "eval_t65_70", "name", "n_members", "members"]
df_res[cols_codabench].to_csv(ENS_EVAL_DIR / "eval_codabench.csv", index=False)
print(f"Saved {ENS_EVAL_DIR / 'eval_codabench.csv'}")

# Save index_ens.csv in dont_touch/ens_eval/
cols_index = ["zip", "name", "n_members", "eval_score", "eval_ng_en", "eval_ng_bn", "eval_g_en", "eval_g_bn", "eval_t65_70", "rank"]
df_res[cols_index].to_csv(ENS_EVAL_DIR / "index_ens.csv", index=False)
print(f"Saved {ENS_EVAL_DIR / 'index_ens.csv'}")

print("\n=== TOP 10 IN dont_touch/ens_eval ===")
print(df_res[["rank", "zip", "eval_score", "eval_ng_en", "eval_ng_bn", "eval_g_en", "eval_g_bn", "n_members"]].head(10).to_string(index=False))
