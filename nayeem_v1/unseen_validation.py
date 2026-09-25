import os
import sys
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import preprocessing, metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

# Add baseline_v1 to path
sys.path.insert(0, str(Path(__file__).parent))
from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir


def create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=42):
    """
    Splits the 70 training identities into disjoint Train and Unseen-Validation speakers,
    stratified by gender using meta_file_train_set.csv.
    """
    root = Path(dataset_dir)
    meta_csv = root / "meta_file_train_set.csv"
    if not meta_csv.exists():
        meta_csv = root / "dataset" / "meta_file_train_set.csv"

    face_csv = list(root.glob("**/train_English_faces.csv"))[0]
    voice_csv = list(root.glob("**/train_English_voices.csv"))[0]

    meta = pd.read_csv(meta_csv, header=None, names=["id", "gender"])
    df_f = pd.read_csv(face_csv, header=None)
    df_v = pd.read_csv(voice_csv, header=None)

    labels = df_f.iloc[:, -1].to_numpy()
    faces = df_f.iloc[:, :-1].to_numpy(dtype=np.float32)
    voices = df_v.iloc[:, :-1].to_numpy(dtype=np.float32)

    speaker_ids = sorted(list(set(labels)))
    spk_gender = dict(zip(range(len(meta)), meta["gender"]))

    # Stratified split by gender
    np.random.seed(seed)
    males = [s for s in speaker_ids if spk_gender.get(s) == "m"]
    females = [s for s in speaker_ids if spk_gender.get(s) == "f"]
    np.random.shuffle(males)
    np.random.shuffle(females)

    n_val_males = int(len(males) * val_speaker_ratio)
    n_val_females = int(len(females) * val_speaker_ratio)

    val_spks = set(males[:n_val_males] + females[:n_val_females])
    train_spks = set([s for s in speaker_ids if s not in val_spks])

    train_mask = np.isin(labels, list(train_spks))
    val_mask = np.isin(labels, list(val_spks))

    return {
        "train": {
            "faces": faces[train_mask],
            "voices": voices[train_mask],
            "labels": labels[train_mask],
            "n_speakers": len(train_spks),
        },
        "unseen_val": {
            "faces": faces[val_mask],
            "voices": voices[val_mask],
            "labels": labels[val_mask],
            "n_speakers": len(val_spks),
        },
        "spk_gender": spk_gender,
    }


def compute_unseen_eer(emb_f, emb_v, val_labels, spk_gender, seed=42):
    """
    Evaluates cross-modal verification on UNSEEN identities under:
    1. Standard Track (no_gender constraint): random negative pairs from different unseen speakers.
    2. Gender-Constrained Track: negative pairs restricted to different unseen speakers of the SAME gender.
    """
    def calc_eer(gt, scores):
        fpr, tpr, _ = metrics.roc_curve(gt, scores)
        fnr = 1.0 - tpr
        try:
            f = interp1d(fpr, tpr)
            return brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
        except Exception:
            min_idx = np.argmin(np.abs(fnr - fpr))
            return (fpr[min_idx] + fnr[min_idx]) / 2.0

    # Positive pairs: face and voice belong to the same sample
    pos_dists = np.linalg.norm(emb_f - emb_v, axis=1)

    # Random permutation for negatives
    np.random.seed(seed)
    perm_neg = np.random.permutation(len(val_labels))
    diff_id_mask = val_labels != val_labels[perm_neg]

    # Track 1: Standard Unseen (random different-identity negatives)
    neg_dists_std = np.linalg.norm(emb_f[diff_id_mask] - emb_v[perm_neg][diff_id_mask], axis=1)
    scores_std = -np.concatenate([pos_dists, neg_dists_std])
    gt_std = np.concatenate([np.ones(len(pos_dists)), np.zeros(len(neg_dists_std))])
    eer_std = calc_eer(gt_std, scores_std)

    # Track 2: Gender-Constrained Unseen (same-gender different-identity negatives)
    val_genders = np.array([spk_gender.get(l) for l in val_labels])
    same_gen_diff_id = diff_id_mask & (val_genders == val_genders[perm_neg])
    neg_dists_gen = np.linalg.norm(emb_f[same_gen_diff_id] - emb_v[perm_neg][same_gen_diff_id], axis=1)
    scores_gen = -np.concatenate([pos_dists, neg_dists_gen])
    gt_gen = np.concatenate([np.ones(len(pos_dists)), np.zeros(len(neg_dists_gen))])
    eer_gen = calc_eer(gt_gen, scores_gen)

    return eer_std, eer_gen


def run_unseen_benchmark(dataset_dir=None, epochs=40, batch_size=128, lr=1e-4, alpha=2.0, seed=42):
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    print("[Benchmark] Creating Speaker-Disjoint Split...")
    split_data = create_unseen_speaker_split(dataset_dir, val_speaker_ratio=0.20, seed=seed)

    tr = split_data["train"]
    val = split_data["unseen_val"]
    spk_gender = split_data["spk_gender"]

    print(f"  + Training Identities:       {tr['n_speakers']} (Samples: {len(tr['faces'])})")
    print(f"  + Unseen Validation IDs:     {val['n_speakers']} (Samples: {len(val['faces'])})")

    # Encode train labels
    le = preprocessing.LabelEncoder()
    tr_y = le.fit_transform(tr["labels"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark] Training FOP on {tr['n_speakers']} speakers for {epochs} epochs using {device}...")

    model = FOP(face_feat_dim=4096, voice_feat_dim=192, dim_embed=128, n_class=tr["n_speakers"]).to(device)
    criterion = FOPLoss(alpha=alpha).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    n_batches = len(tr["faces"]) // batch_size
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr["faces"]))
        for b in range(n_batches):
            b_idx = perm[b * batch_size : (b + 1) * batch_size]
            f = torch.tensor(tr["faces"][b_idx]).to(device)
            v = torch.tensor(tr["voices"][b_idx]).to(device)
            y = torch.tensor(tr_y[b_idx]).to(device)

            optimizer.zero_grad()
            [fused, logits], _, _ = model(f, v)
            loss, _, _, _, _ = criterion(fused, logits, y)
            loss.backward()
            optimizer.step()

        if ep % 10 == 0 or ep == epochs:
            print(f"  + Finished Epoch [{ep:02d}/{epochs:02d}]")

    print("\n[Benchmark] Evaluating on UNSEEN Identities...")
    model.eval()
    with torch.no_grad():
        t_vf = torch.tensor(val["faces"]).to(device)
        t_vv = torch.tensor(val["voices"]).to(device)
        emb_f, emb_v = model.get_embeddings(t_vf, t_vv)
        emb_f = emb_f.cpu().numpy()
        emb_v = emb_v.cpu().numpy()

    eer_std, eer_gen = compute_unseen_eer(emb_f, emb_v, val["labels"], spk_gender, seed=seed)
    overall_eer = (eer_std + eer_gen) / 2.0

    print("\n" + "=" * 65)
    print(f"  LOCAL UNSEEN-SPEAKER BENCHMARK RESULTS ({val['n_speakers']} Disjoint Identities)")
    print("=" * 65)
    print(f"  Standard Unseen EER:            {eer_std * 100:.2f}%  (Official Baseline Dev: 32.54%)")
    print(f"  Gender-Constrained Unseen EER:   {eer_gen * 100:.2f}%  (Official Baseline Dev: 32.99%)")
    print(f"  Average Local Unseen EER:       {overall_eer * 100:.2f}%")
    print("=" * 65)
    return eer_std, eer_gen, overall_eer


if __name__ == "__main__":
    run_unseen_benchmark()
