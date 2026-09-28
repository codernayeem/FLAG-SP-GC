import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.absolute(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2.0 * 100.0

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")

# Load face and voice embeddings for dev gender tracks
print("Testing Gender-Orthogonal Manifold Diffusion...")

# Face models: ArcFace R100, Buffalo, AdaFace, FaceNet
# Voice models: ECAPA, WavLM
f_r100_en = pd.read_parquet("nym_data/face/arcface_r100/dev_gender_English_r100_512d.parquet")
v_ecapa_en = pd.read_parquet("nym_data/voice/ecapa/dev_gender_English_ecapa_full.parquet")

f_r100_bn = pd.read_parquet("nym_data/face/arcface_r100/dev_gender_Bangla_r100_512d.parquet")
v_ecapa_bn = pd.read_parquet("nym_data/voice/ecapa/dev_gender_Bangla_ecapa_full.parquet")

print(f"Face EN shape: {f_r100_en.shape}, Voice EN shape: {v_ecapa_en.shape}")
print(f"Face BN shape: {f_r100_bn.shape}, Voice BN shape: {v_ecapa_bn.shape}")
