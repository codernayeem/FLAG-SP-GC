"""Unified Model Selection & Dynamics Report Generator.
Reads all experimental CSVs in model_selection/results/ and outputs the multi-stage selection tables.

Usage:
    python model_selection/generate_full_report.py
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parent / "results"

def print_section(title: str):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)

def main():
    # 1. Forward Selection
    print_section("STAGE 1: GREEDY FORWARD FEATURE SELECTION (FACE)")
    f_path = R / "summary_forward_face.csv"
    if f_path.exists():
        df_f = pd.read_csv(f_path)
        print(df_f[["n_face", "added", "mean", "sd", "ng", "g"]].round(3).to_string(index=False))

    # 2. Input Dropout Study
    print_section("STAGE 2: INPUT ANTI-CO-ADAPTATION REGULARIZATION (p_in)")
    p_path = R / "pin_study.csv"
    if p_path.exists():
        df_p = pd.read_csv(p_path)
        summ_p = df_p.groupby("value")[["mean", "no_gender", "gender"]].agg(["mean", "std"]).round(3)
        print(summ_p)

    # 3. Schedule Dynamics Study
    print_section("STAGE 3: SCHEDULE DYNAMICS & HORIZONS")
    s_path = R / "schedule_dynamics_study.csv"
    if s_path.exists():
        df_s = pd.read_csv(s_path)
        summ_s = df_s.groupby("name")[["mean", "no_gender", "gender"]].agg(["mean", "std"]).round(3)
        print(summ_s)

    # 4. Hard Batch Geometry
    print_section("STAGE 4: HARD-BATCH GEOMETRY (hard_ids)")
    h_path = R / "hard_ids_study.csv"
    if h_path.exists():
        df_h = pd.read_csv(h_path)
        summ_h = df_h.groupby("value")[["mean", "no_gender", "gender"]].agg(["mean", "std"]).round(3)
        print(summ_h)

    # 5. Demographic Cue Calibration
    print_section("STAGE 5: DEMOGRAPHIC CUE CALIBRATION (w_g on gender track)")
    g_path = R / "gender_track_study.csv"
    if g_path.exists():
        df_g = pd.read_csv(g_path)
        summ_g = df_g.groupby("w_g")[["gender_eer", "mean_eer"]].agg(["mean", "std"]).round(3)
        print(summ_g)

    print("\nReport generation completed successfully.")

if __name__ == "__main__":
    main()
