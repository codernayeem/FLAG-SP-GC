"""Shared helpers for the sub-20 push: data loading, GT scoring, zip writing.

Runs both locally (repo layout) and on Kaggle (/kaggle/input/flag-2027-master-embeddings).
Internally every score is a SIMILARITY (higher = same). Only write_zip negates (SCORE_SIGN = -1).
The GT file is used only as pair_id -> label for evaluation; it never feeds training.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SCORE_SIGN = -1  # CodaBench scorer: lower = same (ledger p001/p002)

_CANDIDATES = [
    Path("/kaggle/input/flag-2027-master-embeddings"),
    Path("/kaggle/input/datasets/nayeem898/flag-2027-master-embeddings"),
    Path(__file__).resolve().parents[1] / "nym_data" / "master_embeddings_kaggle",
]
ROOT = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[-1])
REPO = Path(__file__).resolve().parents[1]

LISTS = [  # (list name, manifest stem, submission file)
    ("no_gender_English", "dev_no_gender_English", "no_gender/sub_score_v4_English_heard.txt"),
    ("no_gender_Bangla", "dev_no_gender_Bangla", "no_gender/sub_score_v4_Bangla_unheard.txt"),
    ("gender_English", "dev_gender_English", "gender/sub_score_v4_English_heard.txt"),
    ("gender_Bangla", "dev_gender_Bangla", "gender/sub_score_v4_Bangla_unheard.txt"),
]
CELL_SHORT = {"no_gender_English": "NG-En", "no_gender_Bangla": "NG-Bn",
              "gender_English": "G-En", "gender_Bangla": "G-Bn"}

# encoder -> (folder, filename template); {split} in train_real, train_aug_*, dev_<list>
ENC = {
    "vgg": ("face/vggface_fc7", "{split}_vggface_fc7_4096d.parquet"),
    "r100": ("face/arcface_r100", "{split}_r100_512d.parquet"),
    "ada": ("face/adaface", "{split}_adaface_512d.parquet"),
    "buf": ("face/arcface_buffalo", "{split}_arcface_512d.parquet"),
    "fnet": ("face/facenet", "{split}_facenet_512d.parquet"),
    "age768": ("face/vit_age", "{split}_vit_age_768d.parquet"),
    "age9": ("face/vit_age", "{split}_vit_age_logits_9d.parquet"),
    "wes": ("voice/wespeaker", "{split}_wespeaker_full.parquet"),
    "wes_sm": ("voice/wespeaker", "{split}_wespeaker_seg_mean.parquet"),
    "wavlm": ("voice/wavlm", "{split}_wavlm_full.parquet"),
    "wavlm_sm": ("voice/wavlm", "{split}_wavlm_seg_mean.parquet"),
    "ecapa": ("voice/ecapa", "{split}_ecapa_full.parquet"),
    "ecapa_sm": ("voice/ecapa", "{split}_ecapa_seg_mean.parquet"),
    "mecapa": ("voice/moorlee_ecapa", "{split}_moorlee_ecapa_192d.parquet"),
    "mgender": ("voice/moorlee_ecapa", "{split}_moorlee_gender_scores.parquet"),
}
FACE_ENC = {"clip", "hc_img", "vgg", "r100", "ada", "buf", "fnet", "age768", "age9"}

# external sets: (folder, metadata, {enc: file})
EXT = {
    "vox2t": ("external/ext1_vox2_test", "ext1_vox2test_metadata.parquet",
              {"vgg": "ext1_vox2test_vggface_fc7_4096d.parquet", "wes": "ext1_vox2test_wespeaker_256d.parquet"}),
    "vox2t_b": ("external/ext1_vox2_test", "ext_vox2test_metadata.parquet",
                {"r100": "ext_vox2test_arcface_r100_512d.parquet", "ecapa": "ext_vox2test_ecapa_192d.parquet",
                 "fnet": "ext_vox2test_facenet_512d.parquet", "wavlm": "ext_vox2test_wavlm_512d.parquet",
                 "mgender": "moorlee_gender_scores.parquet"}),
    "mav1": ("external/ext2_mavceleb_v1", "ext_mavv1_metadata.parquet",
             {"vgg": "ext2_vggface_fc7_4096d.parquet", "wes": "ext2_wespeaker_256d.parquet",
              "r100": "ext_mavv1_arcface_r100_512d.parquet", "ecapa": "ext_mavv1_ecapa_192d.parquet",
              "fnet": "ext_mavv1_facenet_512d.parquet", "wavlm": "ext_mavv1_wavlm_512d.parquet",
              "mgender": "moorlee_gender_scores.parquet"}),
    "mav2": ("external/ext4_mavceleb_v2", "ext_mavv2_metadata.parquet",
             {"wes": "ext4_wespeaker_256d.parquet", "r100": "ext_mavv2_arcface_r100_512d.parquet",
              "ecapa": "ext_mavv2_ecapa_192d.parquet", "fnet": "ext_mavv2_facenet_512d.parquet",
              "wavlm": "ext_mavv2_wavlm_512d.parquet", "senet": "ext_mavv2_senet50_2048d.parquet",
              "mgender": "moorlee_gender_scores.parquet"}),
    "mav3": ("external/ext3_mavceleb_v3", "ext_mavv3_metadata.parquet",
             {"vgg": "ext3_vggface_fc7_4096d.parquet", "wes": "ext3_wespeaker_256d.parquet",
              "r100": "ext_mavv3_arcface_r100_512d.parquet", "ecapa": "ext_mavv3_ecapa_192d.parquet",
              "fnet": "ext_mavv3_facenet_512d.parquet", "wavlm": "ext_mavv3_wavlm_512d.parquet",
              "mgender": "moorlee_gender_scores.parquet"}),
}


def manifest(stem: str) -> pd.DataFrame:
    p = ROOT / "manifests" / f"{stem}_test.txt" if stem.startswith("dev_") else ROOT / "manifests" / f"{stem}.txt"
    if stem.startswith("dev_"):
        df = pd.read_csv(p, sep=" ", header=None, names=["pair_id", "voice", "face"])
    else:
        df = pd.read_csv(p, sep=" ", header=None, names=["pair_id", "label", "voice", "face", "spk", "n"])
    return df


HC = Path(__file__).with_name("feats")


def load(enc: str, split: str) -> np.ndarray:
    """Rows in manifest order. split: 'train_real', 'train_aug_flip', 'dev_gender_Bangla', ..."""
    if enc in ("clip",):  # re-extracted by kaggle/vox2dev (flag_<enc>_<split>.npy)
        p = HC / f"flag_{enc}_{split if (HC / f'flag_{enc}_{split}.npy').exists() else 'train_real'}.npy"
        return np.load(p).astype(np.float32)
    if enc.startswith("hc_"):  # handcrafted stats (handcrafted.py); aug splits fall back to real
        sp = split if (HC / f"{enc}_{split}.npy").exists() else "train_real"
        return np.load(HC / f"{enc}_{sp}.npy").astype(np.float32)
    folder, tpl = ENC[enc]
    p = ROOT / folder / tpl.format(split=split)
    if not p.exists() and split.startswith("train_aug"):  # encoder without this augmentation: clean copy
        p = ROOT / folder / tpl.format(split="train_real")
    df = pd.read_parquet(p)
    return df.to_numpy(np.float32)


def train_meta() -> pd.DataFrame:
    m = manifest("train_English")
    g = None
    for p in [REPO / "dataset" / "meta_file_train_set.csv", ROOT / "pairs" / "meta_file_train_set.csv"]:
        if p.exists():
            g = pd.read_csv(p, header=None, names=["spk", "gender"])
            break
    if g is None:  # Kaggle: gender table shipped next to this file
        g = pd.read_csv(Path(__file__).with_name("train_gender.csv"), header=None, names=["spk", "gender"])
    m = m.merge(g, on="spk", how="left")
    assert m.gender.notna().all()
    return m


VOX2DEV_ENC = {"fnet": "fnet", "age768": "age768_raw", "age9": "age9", "clip": "clip", "wes": "wes", "ecapa": "ecapa"}


def ext_meta(name: str) -> pd.DataFrame:
    if name == "vox2dev":
        return pd.read_parquet(HC / "vox2dev_meta.parquet")
    folder, meta, _ = EXT[name]
    local_p = Path(__file__).resolve().parent / folder / meta
    if local_p.exists():
        return pd.read_parquet(local_p)
    return pd.read_parquet(ROOT / folder / meta)


def ext_load(name: str, enc: str) -> np.ndarray:
    """Raises KeyError when the set has no such encoder."""
    if name == "vox2dev":
        return np.load(HC / f"vox2dev_{VOX2DEV_ENC[enc]}.npy").astype(np.float32)
    folder, _, files = EXT[name]
    local_p = Path(__file__).resolve().parent / folder / files[enc]
    if local_p.exists():
        return pd.read_parquet(local_p).to_numpy(np.float32)
    return pd.read_parquet(ROOT / folder / files[enc]).to_numpy(np.float32)


# ---------------------------------------------------------------- metrics
def eer(y: np.ndarray, s: np.ndarray) -> float:
    """EER for similarity scores (higher = same); same interpolation as the GT estimator."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    o = np.argsort(s, kind="mergesort")[::-1]
    s, y = s[o], y[o]
    idx = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    tpr, fpr = tps / tps[-1], fps / fps[-1]
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


_GT = None


def gt() -> dict:
    global _GT
    if _GT is None:
        cands = [REPO / "ground_truth_estimator" / "ground_truth_labels.json",
                 Path(__file__).with_name("gt_labels.json")]
        p = next(c for c in cands if c.exists())
        raw = json.load(open(p))
        _GT = {k: int(v["label"]) if isinstance(v, dict) else int(v) for k, v in raw.items()}
    return _GT


def score_gt(scores: dict[str, np.ndarray], verbose: bool = True, tag: str = "") -> dict:
    """scores: list name -> similarity array in manifest order. Returns per-cell EER (%) + overall."""
    g = gt()
    out = {}
    for name, stem, _ in LISTS:
        if name not in scores:
            continue
        pid = manifest(stem).pair_id.values
        y = np.array([g[p] for p in pid])
        out[CELL_SHORT[name]] = 100 * eer(y, scores[name])
    if len(out) == 4:
        out["overall"] = float(np.mean(list(out.values())))
    if verbose:
        print(f"[GT] {tag:<40s} " + "  ".join(f"{k} {v:5.2f}" for k, v in out.items()), flush=True)
    return out


def write_zip(scores: dict[str, np.ndarray], path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, stem, sub in LISTS:
            pid = manifest(stem).pair_id.values
            s = np.asarray(scores[name], float)
            assert s.shape == pid.shape and np.isfinite(s).all(), name
            z.writestr(sub, "".join(f"{p} {SCORE_SIGN * v:.6f}\n" for p, v in zip(pid, s)))
    return path


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
