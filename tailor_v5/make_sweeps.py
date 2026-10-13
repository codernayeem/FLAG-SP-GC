"""Write the tailor_v5 study sweeps (probe.py format). python tailor_v5/make_sweeps.py

a_data.yaml: which training distribution moves which EER cell, on VoxBlink2 snapshot s2 (fixed).
  ref        p020 recipe (sa = VoxCeleb2 South Asian 455, savb = South Asian VoxBlink2 6,190, 50/50, two-phase)
  loo_<g>    leave one group out (share 0 in both phases; other shares renormalise)
  n<k>       South Asian VoxBlink2 scaling: savb = nested random subset of k speakers, the rest excluded
  reg_<t>    region at equal size: ONE target group t of 455 identities (share 0.2, late 0.5), every other
             South Asian identity excluded; nosa = no target group at all. Targets: sa_vox2 (VoxCeleb2 South Asian),
             vb2_hi / vb2_ur / vb2_drav (ta te ml kn) / vb2_saoth (ne mr pa si gu sd), controls vb2_nonsa and vox2_nonsa
             (random non-South-Asian VoxBlink2 / VoxCeleb2 dev identities).
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
IDS, V5 = "tailor_data/work/idsets", "tailor_data/work/idsets/v5"
SNAP = "rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
HEADS = {"a": "tailor_v5/configs/head_a.yaml", "b": "tailor_v5/configs/head_b.yaml"}
O1 = {"flag": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.4, "vox2test": 0.05, "voxblink2": 0.05}
O2 = {"flag": 0.3, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.05, "vox2test": 0.025, "voxblink2": 0.025}


# tailor_v5 D: encoder fusion, loss and training-procedure variants (tv2.train docstring); d_ref = c1_ref re-run
D_VARIANTS = {
    "d_ref": [],
    # encoder fusion inside each tower
    "d_bdrop25": ["model.block_drop=0.25"], "d_bgate": ["model.block_gate=true"], "d_adapter": ["model.adapter=256"],
    "d_late": ["model.fusion=late"], "d_late_blk": ["model.fusion=late", "model.w_block=0.3"],
    "d_gated": ["model.fusion=gated"], "d_attn": ["model.fusion=attn"],
    # objective
    "d_siglip": ["model.loss=siglip"], "d_ltau": ["model.learn_tau=true"], "d_margin": ["model.nce_margin=0.1"],
    "d_hcl": ["model.hcl_beta=0.1"], "d_ls": ["model.label_smooth=0.1"], "d_proxy": ["model.w_proxy=0.3"],
    "d_intra": ["model.w_intra=0.3"], "d_rkdx": ["model.rkd={w: 0.5, mode: cross, t: 0.1}"],
    "d_rkds": ["model.rkd={w: 0.5, mode: self, t: 0.1}"], "d_unif": ["model.w_unif=0.1"],
    "d_gadv": ["model.gadv={w: 0.1}"],
    # training procedure
    "d_xbm": ["train.xbm={size: 4096, start: 0.25}"], "d_mixup": ["train.mixup={frac: 0.25, alpha: 0.4}"],
    "d_ema": ["train.ema=0.999"],
    # past techniques on today's data and encoders
    "d_tau04_dim128": ["model.tau=0.04", "model.dim=128"], "d_hb03": ["train.hard_batches=0.3"],
    "d_aug": ["train.aug=true"], "d_mlp": ["model.hidden=1024", "model.p_hidden=0.6", "model.p_in=0.5"],
    "d_steps8k": ["train.steps=8000"], "d_batch1024": ["train.batch=1024"],
}


def fmt(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {v}" for k, v in d.items()) + "}"


def run(name: str, groups: dict, s1: dict, s2: dict, drop=()) -> dict:
    s1 = {**O1, **s1}
    s2 = {**O2, **s2}
    for g in drop:
        s1[g] = s2[g] = 0
    return {"name": name, "set": [SNAP, f"train.id_groups={fmt(groups)}", f"train.shares={fmt(s1)}",
                                  f"train.late={{from: 0.85, shares: {fmt(s2)}}}"]}


def main() -> None:
    split = {"sa": f"{IDS}/vox2dev_southasia.txt", "savb": f"{IDS}/vb2_southasia_s2.txt"}
    sa = ({"sa": 0.1, "savb": 0.1}, {"sa": 0.25, "savb": 0.25})
    runs = [run("ref", split, *sa)]
    runs += [run(f"loo_{g}", split, *sa, drop=[g])
             for g in ["flag", "mavv1", "mavv3", "vox2dev", "vox2test", "voxblink2", "sa", "savb"]]
    for k in (750, 1500, 3000):  # excluded rest first, the subset group after it (later id_groups win)
        runs.append(run(f"n{k}", {"xsa": f"{V5}/vb2_sa_rest_{k}.txt", **{"sa": split["sa"], "savb": f"{V5}/vb2_sa_{k}.txt"}},
                        {**sa[0], "xsa": 0}, {**sa[1], "xsa": 0}))
    runs.append(run("reg_nosa", {"xsa": f"{V5}/sa_all_s2.txt"}, {"xsa": 0}, {"xsa": 0}))
    targets = {"sa_vox2": f"{IDS}/vox2dev_southasia.txt", "vb2_hi": f"{V5}/vb2_hi_455.txt", "vb2_ur": f"{V5}/vb2_ur_455.txt",
               "vb2_drav": f"{V5}/vb2_drav_455.txt", "vb2_saoth": f"{V5}/vb2_saoth_455.txt",
               "vb2_nonsa": f"{V5}/vb2_nonsa_455.txt", "vox2_nonsa": f"{V5}/vox2_nonsa_455.txt"}
    for t, f in targets.items():
        runs.append(run(f"reg_{t}", {"xsa": f"{V5}/sa_all_s2.txt", "tgt": f}, {"xsa": 0, "tgt": 0.2},
                        {"xsa": 0, "tgt": 0.5}))
    write("a_data", runs)
    # a_data2 (2026-10-12, from the first a_data rows: leaving out MAV v3 (-0.72 EST) or VoxCeleb2 test (-0.54) helps
    # the estimator at equal CV): both out, then confirm with 5 new seeds (10-14)
    a2 = [run("loo_mavv3_vox2test", split, *sa, drop=["mavv3", "vox2test"])]
    conf = ["seed=10", "seeds=5"]
    a2 += [{"name": f"c_{r['name']}", "set": [*r["set"], *conf]} for r in [runs[0], runs[3], runs[5], a2[0]]]
    write("a_data2", a2)
    # c_vb2enc (B5, after the vgen3 extraction): VoxBlink2-pretrained WeSpeaker SimAM-ResNet100 voice encoders on the
    # recipe without MAV v3 (reference = a_data loo_mavv3, same seeds 0-2)
    base = runs[3]["set"]  # loo_mavv3
    v0 = ["wespeaker_r293", "ecapa_sb", "wespeaker_r34", "aud24_l12"]
    enc = {"vb_add100": [*v0, "vb2_samr100"], "vb_add100ft": [*v0, "vb2_samr100ft"],
           "vb_addboth": [*v0, "vb2_samr100", "vb2_samr100ft"],
           "vb_swap100ft": ["vb2_samr100ft", "ecapa_sb", "wespeaker_r34", "aud24_l12"],
           "vb_swap100": ["vb2_samr100", "ecapa_sb", "wespeaker_r34", "aud24_l12"]}
    write("c_vb2enc", [{"name": k, "set": [*base, f"voice=[{', '.join(v)}]"]} for k, v in enc.items()])
    # c_vb2enc2 (2026-10-12): adding a VoxBlink2 encoder gave CV -0.5 to -0.9 (every cell group) at an estimator tie;
    # confirm the three "add" variants with seeds 10-14 (reference a_data2 c_loo_mavv3)
    write("c_vb2enc2", [{"name": f"c_{k}", "set": [*base, f"voice=[{', '.join(v)}]", *conf]}
                        for k, v in enc.items() if k.startswith("vb_add")])
    # c1_attr (2026-10-13, after B4: the system's EER on attribute-matched negatives is ~31 vs ~14): p022 recipe
    # (loo_mavv3 + vb2_samr100ft, age cue on English lists only) with attribute-matched negatives in training.
    # Controls: the reference and the old gender-only within-gender term (w_wg, neutral in tailor_v2).
    p22 = [*base, f"voice=[{', '.join(enc['vb_add100ft'])}]", "score.age_agree.langs=[English]"]
    c1 = {"c1_ref": [], "c1_wg03": ["model.w_wg=0.3"],
          "c1_an03_b5": ["train.attr_neg={w: 0.3, band: 5}"], "c1_an10_b5": ["train.attr_neg={w: 1.0, band: 5}"],
          "c1_an03_b10": ["train.attr_neg={w: 0.3, band: 10}"],
          "c1_ab25_b5": ["train.attr_batches={p: 0.25, band: 5}"], "c1_ab50_b5": ["train.attr_batches={p: 0.5, band: 5}"],
          "c1_ab25_an03": ["train.attr_batches={p: 0.25, band: 5}", "train.attr_neg={w: 0.3, band: 5}"]}
    write("c1_attr", [{"name": k, "set": [*p22, *v]} for k, v in c1.items()])
    # d_screen (2026-10-13, USER REQUEST: 10-20 fusion / loss techniques on the best head + data, then verify the
    # promising ones): p022 recipe, probe heads a + b, seeds 0-2; selection rule and later stages in d_select.py
    write("d_screen", [{"name": k, "set": [*p22, *v]} for k, v in D_VARIANTS.items()])
    # b_nap: voice nuisance attribute projection on the ref recipe (tv2.train.fill_nap): language shift of one speaker
    # (k sweep) vs controls (same-language session halves, random directions of the same size)
    ref = runs[0]["set"]
    nap = [("lang", 2), ("lang", 4), ("lang", 8), ("lang", 16), ("session", 4), ("session", 8), ("random", 8)]
    write("b_nap", [{"name": f"nap_{m}{k}", "set": [*ref, f"model.nap={{k: {k}, mode: {m}}}"]} for m, k in nap])


def write(name: str, runs: list[dict]) -> None:
    (ROOT / "sweeps" / f"{name}.yaml").write_text(yaml.safe_dump({"heads": HEADS, "runs": runs}, sort_keys=False, width=250))
    print(name, len(runs), "runs")


if __name__ == "__main__":
    main()
