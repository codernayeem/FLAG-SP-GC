import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn import preprocessing
from sklearn.model_selection import train_test_split


class MultimodalDataset(Dataset):
    """Dataset for paired face and voice features."""
    def __init__(self, faces, voices, labels=None):
        self.faces = torch.as_tensor(faces, dtype=torch.float32)
        self.voices = torch.as_tensor(voices, dtype=torch.float32)
        if labels is not None:
            self.labels = torch.as_tensor(labels, dtype=torch.long)
        else:
            self.labels = None

    def __len__(self):
        return len(self.faces)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.faces[idx], self.voices[idx], self.labels[idx]
        return self.faces[idx], self.voices[idx]


def find_dataset_dir(search_dirs=None):
    """
    Search for dataset directory in multiple common locations:
    - Current directory / dataset
    - Kaggle input dirs (/kaggle/input/...)
    - Sibling dirs
    """
    if search_dirs is None:
        search_dirs = [
            "./dataset",
            "../dataset",
            "f:/FLAG-SP-GC/dataset",
            "/kaggle/input/flag-sp-gc-dataset",
            "/kaggle/input/dataset",
            "/kaggle/working/dataset",
        ]
    for p in search_dirs:
        p_path = Path(p)
        if p_path.exists():
            # Check for train_set and dev_set
            if (p_path / "train_set").exists() or (p_path / "train_set.zip").exists():
                return p_path.resolve()
    return None


def load_train_features(dataset_root):
    """
    Loads training faces and voices from train_set.
    Returns:
        face_feats (numpy array [N, 4096])
        voice_feats (numpy array [N, 192])
        labels (numpy array [N], 0..n_classes-1)
        label_encoder (LabelEncoder)
    """
    root = Path(dataset_root)
    face_csv = None
    voice_csv = None

    # Possible candidate paths for train features
    face_candidates = [
        root / "train_set" / "features" / "faces" / "train_English_faces.csv",
        root / "train_set" / "features" / "train_English_faces.csv",
        root / "features" / "faces" / "train_English_faces.csv",
    ]
    voice_candidates = [
        root / "train_set" / "features" / "voices" / "train_English_voices.csv",
        root / "train_set" / "features" / "train_English_voices.csv",
        root / "features" / "voices" / "train_English_voices.csv",
    ]

    for c in face_candidates:
        if c.exists():
            face_csv = c
            break
    for c in voice_candidates:
        if c.exists():
            voice_csv = c
            break

    if face_csv is None or voice_csv is None:
        raise FileNotFoundError(f"Could not locate train features under {dataset_root}")

    print(f"[Dataset] Loading train faces from: {face_csv}")
    df_face = pd.read_csv(face_csv, header=None)
    face_label = df_face.iloc[:, -1].to_numpy()
    face_feats = df_face.iloc[:, 0:-1].to_numpy(dtype=np.float32)

    print(f"[Dataset] Loading train voices from: {voice_csv}")
    df_voice = pd.read_csv(voice_csv, header=None)
    voice_label = df_voice.iloc[:, -1].to_numpy()
    voice_feats = df_voice.iloc[:, 0:-1].to_numpy(dtype=np.float32)

    # Verification: face and voice rows must have identical identity labels
    if not np.array_equal(face_label.astype(np.int64), voice_label.astype(np.int64)):
        mismatch = np.sum(face_label.astype(np.int64) != voice_label.astype(np.int64))
        raise ValueError(f"Face and voice labels disagree on {mismatch} rows!")

    le = preprocessing.LabelEncoder()
    labels = le.fit_transform(face_label)
    n_classes = len(le.classes_)
    print(f"[Dataset] Successfully loaded {len(face_feats)} samples across {n_classes} classes.")
    return face_feats, voice_feats, labels, le


def get_train_val_loaders(face_feats, voice_feats, labels, val_size=0.15, batch_size=128, seed=42):
    """Creates stratified train and validation DataLoaders."""
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_size, random_state=seed, stratify=labels
    )

    train_ds = MultimodalDataset(face_feats[train_idx], voice_feats[train_idx], labels[train_idx])
    val_ds = MultimodalDataset(face_feats[val_idx], voice_feats[val_idx], labels[val_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def load_dev_track(dataset_root, track="gender", lang="English"):
    """
    Loads dev set for a specific track ('gender' or 'no_gender') and language ('English' or 'Bangla').
    Returns:
        pair_ids (list of str): pair IDs from the test.txt file
        face_feats (numpy array [M, 4096])
        voice_feats (numpy array [M, 192])
    """
    root = Path(dataset_root)
    # dev_set candidate locations
    dev_root = root / "dev_set" if (root / "dev_set").exists() else root

    track_dir = dev_root / track
    txt_file = track_dir / f"{lang}_test.txt"
    face_csv = track_dir / "features" / f"{lang}_test_faces.csv"
    voice_csv = track_dir / "features" / f"{lang}_test_voices.csv"

    if not txt_file.exists():
        raise FileNotFoundError(f"Dev pair text file not found: {txt_file}")
    if not face_csv.exists() or not voice_csv.exists():
        raise FileNotFoundError(f"Dev feature files not found in: {track_dir / 'features'}")

    pair_ids = []
    with open(txt_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                pair_ids.append(line.split()[0])

    df_face = pd.read_csv(face_csv, header=None)
    df_voice = pd.read_csv(voice_csv, header=None)

    face_feats = df_face.to_numpy(dtype=np.float32)
    voice_feats = df_voice.to_numpy(dtype=np.float32)

    assert len(pair_ids) == len(face_feats) == len(voice_feats), (
        f"Length mismatch: {len(pair_ids)} keys vs {len(face_feats)} face vs {len(voice_feats)} voice"
    )

    return pair_ids, face_feats, voice_feats
