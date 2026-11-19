"""Targeted Study Runner for Model Selection Experiments.

Provides automated CLI execution to run or reproduce each empirical study:
    python model_selection/run_studies.py --study schedule
    python model_selection/run_studies.py --study pin
    python model_selection/run_studies.py --study hard_ids
    python model_selection/run_studies.py --study gender_weights
    python model_selection/run_studies.py --study all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final_sub"))
import core as C

def run_schedule_study(seeds: list[int] = [0, 1, 2]):
    print("\n>>> Running Schedule Dynamics Study...")
    c = C.context()
    cfg = C.SYSTEM
    schedules = [
        ("cosine_1k_full", 1000, 1000),
        ("cosine_2k_stop1k", 2000, 1000),
        ("cosine_4k_stop1k", 4000, 1000),
        ("cosine_8k_stop1k", 8000, 1000),
        ("constant_1k", 1000000, 1000),
    ]
    results = []
    for name, steps, stop in schedules:
        over = {"train.steps": steps, "train.stop": stop}
        for seed in seeds:
            c_cfg = C.make_config(cfg["face"], cfg["voice"], over)
            model = C.fit(c_cfg, c["held"], seed)
            res = C.evaluate(model, c_cfg)
            row = {"name": name, "steps": steps, "stop": stop, "seed": seed, **res}
            results.append(row)
            print(f"[{name}] seed {seed}: mean {res['mean']:.3f} (ng: {res['no_gender']:.3f}, g: {res['gender']:.3f})", flush=True)
    df = pd.DataFrame(results)
    out = C.RESULTS / "schedule_dynamics_study.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(df.groupby("name")[["mean", "no_gender", "gender"]].agg(["mean", "std"]))

def run_pin_study(seeds: list[int] = [0, 1, 2]):
    print("\n>>> Running Input Dropout (p_in) Anti-Co-Adaptation Study...")
    c = C.context()
    cfg = C.SYSTEM
    results = []
    for p_in in [0.0, 0.3, 0.5, 0.7, 0.85]:
        over = {"model.p_in": p_in}
        for seed in seeds:
            c_cfg = C.make_config(cfg["face"], cfg["voice"], over)
            model = C.fit(c_cfg, c["held"], seed)
            res = C.evaluate(model, c_cfg)
            row = {"param": "p_in", "value": p_in, "seed": seed, **res}
            results.append(row)
            print(f"[p_in={p_in}] seed {seed}: mean {res['mean']:.3f}", flush=True)
    df = pd.DataFrame(results)
    out = C.RESULTS / "pin_study.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(df.groupby("value")[["mean", "no_gender", "gender"]].agg(["mean", "std"]))

def run_hard_ids_study(seeds: list[int] = [0, 1, 2]):
    print("\n>>> Running Hard-Batch Geometry (hard_ids) Study...")
    c = C.context()
    cfg = C.SYSTEM
    results = []
    for k in [16, 32, 64, 128]:
        over = {"train.hard_ids": k}
        for seed in seeds:
            c_cfg = C.make_config(cfg["face"], cfg["voice"], over)
            model = C.fit(c_cfg, c["held"], seed)
            res = C.evaluate(model, c_cfg)
            row = {"param": "hard_ids", "value": k, "seed": seed, **res}
            results.append(row)
            print(f"[hard_ids={k}] seed {seed}: mean {res['mean']:.3f}", flush=True)
    df = pd.DataFrame(results)
    out = C.RESULTS / "hard_ids_study.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(df.groupby("value")[["mean", "no_gender", "gender"]].agg(["mean", "std"]))

def run_gender_weights_study(seeds: list[int] = [0, 1, 2]):
    print("\n>>> Running Gender Track Cue Calibration Study...")
    c = C.context()
    cfg = C.SYSTEM
    results = []
    # Train once per seed, evaluate for each weight (instant evaluation)
    for seed in seeds:
        c_cfg = C.make_config(cfg["face"], cfg["voice"], {})
        print(f"Training seed {seed}...", flush=True)
        model = C.fit(c_cfg, c["held"], seed)
        for wg in [0.0, 0.01, 0.03, 0.06]:
            eval_cfg = C.make_config(cfg["face"], cfg["voice"], {"score.gender_agree.w.gender": wg})
            res = C.evaluate(model, eval_cfg)
            row = {"w_g": wg, "seed": seed, "gender_eer": res["gender"], "mean_eer": res["mean"]}
            results.append(row)
            print(f"  [w_g={wg}] seed {seed}: gender {res['gender']:.3f}, mean {res['mean']:.3f}", flush=True)
    df = pd.DataFrame(results)
    out = C.RESULTS / "gender_track_study.csv"
    df.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(df.groupby("w_g")[["gender_eer", "mean_eer"]].agg(["mean", "std"]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["schedule", "pin", "hard_ids", "gender_weights", "all"], default="all")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.study in ("schedule", "all"):
        run_schedule_study(seeds)
    if args.study in ("pin", "all"):
        run_pin_study(seeds)
    if args.study in ("hard_ids", "all"):
        run_hard_ids_study(seeds)
    if args.study in ("gender_weights", "all"):
        run_gender_weights_study(seeds)

if __name__ == "__main__":
    main()
