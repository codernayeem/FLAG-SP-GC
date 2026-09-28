"""
nym_v0_1: Cross-Validation Split Builder
Mirrors the official Dev Set protocol:
- 5-Fold Stratified Speaker-Disjoint splits (56 train speakers, 14 val speakers per fold).
- For each fold's validation split:
  1. val_no_gender: 1:1 ratio of positive pairs to unconstrained imposter negative pairs.
  2. val_gender: 1:1 ratio of positive pairs to same-gender imposter negative pairs.
- For each fold's train split:
  1:1 balanced positive and negative pairs generated from the 56 training speakers.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_TXT = REPO_ROOT / "dataset/train_set/train_set/train_English.txt"
META_CSV = REPO_ROOT / "dataset/meta_file_train_set.csv"
OUT_DIR = REPO_ROOT / "nym_v0_1/splits"

def build_dev_mirror_splits(seed=42):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    
    # 1. Load metadata and ground truth train samples
    meta_df = pd.read_csv(META_CSV, header=None, names=['spk_id', 'gender'])
    spk_to_gender = dict(zip(meta_df['spk_id'], meta_df['gender']))
    
    with open(TRAIN_TXT) as f:
        raw_lines = [l.strip().split() for l in f if l.strip()]
        
    df_samples = pd.DataFrame(raw_lines, columns=['pair_id', 'label', 'voice_path', 'face_path', 'spk_id', 'age'])
    df_samples['row_idx'] = np.arange(len(df_samples))
    df_samples['gender'] = df_samples['spk_id'].map(spk_to_gender)
    
    print(f"[*] Loaded {len(df_samples)} samples across {df_samples['spk_id'].nunique()} speakers.")
    
    # 2. Use existing speaker folds from kfold_splits to maintain consistency
    kfold_dir = REPO_ROOT / "nym_data/pairs/kfold_splits"
    
    for fold in range(5):
        fold_val_csv = kfold_dir / f"fold_{fold}_val.csv"
        df_v = pd.read_csv(fold_val_csv)
        val_spks = sorted(list(set(df_v['spk_id'].dropna().unique())))
        train_spks = sorted(list(set(df_samples['spk_id'].unique()) - set(val_spks)))
        
        train_df = df_samples[df_samples['spk_id'].isin(train_spks)].copy()
        val_df = df_samples[df_samples['spk_id'].isin(val_spks)].copy()
        
        # 3. Construct Validation Sets mirroring Dev Set tracks
        # A. val_no_gender (Positives + Unconstrained Imposters)
        val_pos = val_df[['row_idx', 'pair_id', 'spk_id', 'gender']].copy()
        val_pos['voice_row_idx'] = val_pos['row_idx']
        val_pos['voice_spk_id'] = val_pos['spk_id']
        val_pos['label'] = 1
        val_pos['track'] = 'no_gender'
        
        # Negative imposter pairs: for each sample, pick a random voice from a different validation speaker
        val_spk_to_indices = {s: val_df[val_df['spk_id'] == s]['row_idx'].values for s in val_spks}
        val_neg_no_gender = []
        for _, row in val_df.iterrows():
            f_spk = row['spk_id']
            other_spks = [s for s in val_spks if s != f_spk]
            chosen_spk = np.random.choice(other_spks)
            chosen_v_idx = np.random.choice(val_spk_to_indices[chosen_spk])
            val_neg_no_gender.append({
                'row_idx': row['row_idx'], # Face row index
                'pair_id': row['pair_id'],
                'spk_id': f_spk,
                'gender': row['gender'],
                'voice_row_idx': chosen_v_idx,
                'voice_spk_id': chosen_spk,
                'label': 0,
                'track': 'no_gender'
            })
        df_val_neg_ng = pd.DataFrame(val_neg_no_gender)
        df_val_no_gender = pd.concat([val_pos, df_val_neg_ng]).sample(frac=1.0, random_state=seed + fold).reset_index(drop=True)
        
        # B. val_gender (Positives + Same-Gender Imposters)
        val_neg_gender = []
        for _, row in val_df.iterrows():
            f_spk = row['spk_id']
            f_gen = row['gender']
            same_gen_spks = [s for s in val_spks if s != f_spk and spk_to_gender[s] == f_gen]
            if len(same_gen_spks) == 0:
                same_gen_spks = [s for s in val_spks if s != f_spk]
            chosen_spk = np.random.choice(same_gen_spks)
            chosen_v_idx = np.random.choice(val_spk_to_indices[chosen_spk])
            val_neg_gender.append({
                'row_idx': row['row_idx'], # Face row index
                'pair_id': row['pair_id'],
                'spk_id': f_spk,
                'gender': row['gender'],
                'voice_row_idx': chosen_v_idx,
                'voice_spk_id': chosen_spk,
                'label': 0,
                'track': 'gender'
            })
        df_val_neg_g = pd.DataFrame(val_neg_gender)
        df_val_gender = pd.concat([val_pos.assign(track='gender'), df_val_neg_g]).sample(frac=1.0, random_state=seed + fold).reset_index(drop=True)
        
        # 4. Construct Training Set (1:1 balanced, same-speaker and hard imposters)
        train_pos = train_df[['row_idx', 'pair_id', 'spk_id', 'gender']].copy()
        train_pos['voice_row_idx'] = train_pos['row_idx']
        train_pos['voice_spk_id'] = train_pos['spk_id']
        train_pos['label'] = 1
        
        train_spk_to_indices = {s: train_df[train_df['spk_id'] == s]['row_idx'].values for s in train_spks}
        train_neg = []
        for _, row in train_df.iterrows():
            f_spk = row['spk_id']
            f_gen = row['gender']
            # 50% same gender imposter, 50% any imposter
            if np.random.rand() > 0.5:
                cand_spks = [s for s in train_spks if s != f_spk and spk_to_gender[s] == f_gen]
            else:
                cand_spks = [s for s in train_spks if s != f_spk]
            if len(cand_spks) == 0:
                cand_spks = [s for s in train_spks if s != f_spk]
            chosen_spk = np.random.choice(cand_spks)
            chosen_v_idx = np.random.choice(train_spk_to_indices[chosen_spk])
            train_neg.append({
                'row_idx': row['row_idx'],
                'pair_id': row['pair_id'],
                'spk_id': f_spk,
                'gender': row['gender'],
                'voice_row_idx': chosen_v_idx,
                'voice_spk_id': chosen_spk,
                'label': 0
            })
        df_train_neg = pd.DataFrame(train_neg)
        df_train_fold = pd.concat([train_pos, df_train_neg]).sample(frac=1.0, random_state=seed + fold).reset_index(drop=True)
        
        # Save splits
        df_train_fold.to_parquet(OUT_DIR / f"fold_{fold}_train.parquet")
        df_val_no_gender.to_parquet(OUT_DIR / f"fold_{fold}_val_no_gender.parquet")
        df_val_gender.to_parquet(OUT_DIR / f"fold_{fold}_val_gender.parquet")
        
        print(f"[+] Fold {fold}: Train={len(df_train_fold)} (56 spks) | Val No-Gender={len(df_val_no_gender)} (14 spks) | Val Gender={len(df_val_gender)} (14 spks)")
        
    print(f"\n[OK] All 5 folds successfully generated in: {OUT_DIR}")

if __name__ == "__main__":
    build_dev_mirror_splits()
