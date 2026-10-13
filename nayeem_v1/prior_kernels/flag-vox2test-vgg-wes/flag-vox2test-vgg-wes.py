"""Kaggle GPU kernel: VGGFace fc7 + WeSpeaker r293 for the 2,586-row VoxCeleb2 test set
(rows of ext_vox2test_metadata.parquet, the set that already has ArcFace/FaceNet/ECAPA/WavLM).

Why: the existing ext1_vox2test_vggface_fc7_4096d.parquet is collapsed (all rows ~one vector)
and its WeSpeaker file covers a different 2,946-row clip set, so the best extval system (all six
encoders) cannot use these 118 identities.

Same recipes as the other external sets (kaggle_kernels/extract_ext2_vggface):
  VGGFace: deepface vgg_face_weights.h5 in a PyTorch VGG-16, BGR - means, 224x224, fc7+ReLU, l2.
  WeSpeaker: ResNet-293 LM ONNX, kaldi fbank 80 + CMN, full utterance, l2.
Frames match the existing ArcFace/FaceNet rows: ffmpeg fps=1, first 2 frames (k = 0, 1).
Media: only the needed clips are read from vox2_test_mp4.zip with HTTP range requests.

Checks (recorded in checks.json; outputs are written either way and judged after the run):
  1. every metadata clip found in the zip, two frames each;
  2. WeSpeaker on clips shared with the old 2,946-row set reproduces the old (healthy) vectors,
     cosine >= 0.99 (pipeline identity);
  3. VGGFace not collapsed (mean-vector norm < 0.6) and same-identity cosine > different-identity.
"""
import io
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.26.0"], check=False)

import cv2
import h5py
import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/tmp/vox2t")
WORK.mkdir(parents=True, exist_ok=True)
OUT = Path("/kaggle/working/vox2test_vgg_wes")
OUT.mkdir(parents=True, exist_ok=True)
print("[*] device", DEVICE, flush=True)

# ---------------------------------------------------------------- inputs from the master dataset
master = next(p.parent for p in Path("/kaggle/input").rglob("ext_vox2test_metadata.parquet"))
meta = pd.read_parquet(master / "ext_vox2test_metadata.parquet")
old_meta = pd.read_parquet(master / "ext1_vox2test_metadata.parquet")
old_wes = pd.read_parquet(master / "ext1_vox2test_wespeaker_256d.parquet").values.astype(np.float32)
parts = meta.pair_id.str.split(":", expand=True)  # vox2test:id:video:stem:k
meta["clip_key"] = parts[1] + "/" + parts[2] + "/" + parts[3]
meta["k"] = parts[4].astype(int)
clips = list(dict.fromkeys(meta["clip_key"]))
print(f"[*] {len(meta)} rows, {len(clips)} clips", flush=True)

# ---------------------------------------------------------------- models
wes_path = WORK / "wespeaker_r293.onnx"
if not wes_path.exists():
    urllib.request.urlretrieve("https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx", wes_path)
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
wes = ort.InferenceSession(str(wes_path), providers=providers)
print("[*] wespeaker providers:", wes.get_providers(), flush=True)

vgg_h5 = WORK / "vgg_face_weights.h5"
if not vgg_h5.exists():
    urllib.request.urlretrieve("https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.h5", vgg_h5)
BGR_MEANS = np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)
CONV_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for v in CONV_CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x)


class Top(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc6 = nn.Linear(512 * 7 * 7, 4096)
        self.fc7 = nn.Linear(4096, 4096)

    def forward(self, p5):
        x = F.relu(self.fc6(p5.flatten(1)))
        return F.relu(self.fc7(x))


def load_vgg(p):
    kernels = []
    with h5py.File(p, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        for name in [n.decode() if isinstance(n, bytes) else n for n in root.attrs["layer_names"]]:
            g = root[name]
            wn = [w.decode() if isinstance(w, bytes) else w for w in g.attrs["weight_names"]]
            if wn:
                kernels.append((np.asarray(g[wn[0]]), np.asarray(g[wn[1]])))
    trunk, top = Trunk(), Top()
    for conv, (k, b) in zip([m for m in trunk.features if isinstance(m, nn.Conv2d)], kernels[:13]):
        conv.weight.data = torch.from_numpy(k.transpose(3, 2, 0, 1).copy())
        conv.bias.data = torch.from_numpy(b.copy())
    k6, b6 = kernels[13]
    top.fc6.weight.data = torch.from_numpy(k6.transpose(3, 2, 0, 1).reshape(4096, -1).copy())
    top.fc6.bias.data = torch.from_numpy(b6.copy())
    k7, b7 = kernels[14]
    top.fc7.weight.data = torch.from_numpy(k7[0, 0].T.copy())
    top.fc7.bias.data = torch.from_numpy(b7.copy())
    return trunk.eval().to(DEVICE), top.eval().to(DEVICE)


trunk, top = load_vgg(vgg_h5)


def vgg_embed(bgr_batch):
    x = torch.from_numpy(bgr_batch.transpose(0, 3, 1, 2)).to(DEVICE)
    with torch.no_grad():
        out = top(trunk(x)).cpu().numpy()
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def wes_embed(wav):
    fb = torchaudio.compliance.kaldi.fbank(wav * (1 << 15), num_mel_bins=80, frame_length=25, frame_shift=10,
                                           dither=0.0, sample_frequency=16000)
    fb = (fb - fb.mean(dim=0, keepdim=True)).unsqueeze(0).numpy()
    out = wes.run(None, {wes.get_inputs()[0].name: fb})[0].squeeze()
    return (out / (np.linalg.norm(out) + 1e-12)).astype(np.float32)


# ---------------------------------------------------------------- remote zip with range reads
class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.s = url, requests.Session()
        self.size = int(self.s.head(url, allow_redirects=True).headers.get("Content-Length", 0))
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def read(self, n=-1):
        if n == -1 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
                break
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        self.pos += len(r.content)
        return r.content


URL = "https://huggingface.co/datasets/ProgramComputer/voxceleb/resolve/main/vox2/vox2_test_mp4.zip"
zf = zipfile.ZipFile(HTTPRangeFile(URL))
members = {}
for n in zf.namelist():
    if n.endswith(".mp4"):
        p = Path(n).parts
        members[f"{p[-3]}/{p[-2]}/{Path(n).stem}"] = n
missing = [c for c in clips if c not in members]
assert not missing, f"{len(missing)} clips not in zip, e.g. {missing[:3]}"
print(f"[+] zip index: {len(members)} mp4, all {len(clips)} needed clips present", flush=True)

# ---------------------------------------------------------------- extract
vgg_rows, wes_rows = {}, {}
t0 = time.time()
for i, c in enumerate(clips):
    mp4 = WORK / "clip.mp4"
    mp4.write_bytes(zf.read(members[c]))
    wav = WORK / "clip.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-ac", "1", "-ar", "16000", str(wav)], check=True)
    sig, sr = torchaudio.load(str(wav))
    if sr != 16000:
        sig = torchaudio.functional.resample(sig, sr, 16000)
    wes_rows[c] = wes_embed(sig.mean(0, keepdim=True))
    for j in WORK.glob("f_*.jpg"):
        j.unlink()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", "fps=1", "-frames:v", "2",
                    str(WORK / "f_%02d.jpg")], check=True)
    frames = sorted(WORK.glob("f_*.jpg"))
    assert len(frames) >= 1, f"{c}: no frames"
    batch = np.stack([cv2.resize(cv2.imread(str(f)), (224, 224)).astype(np.float32) - BGR_MEANS for f in frames])
    for k, v in enumerate(vgg_embed(batch)):
        vgg_rows[(c, k)] = v
    if i % 100 == 0:
        print(f"  {i}/{len(clips)} clips, {time.time() - t0:.0f}s", flush=True)

rows = list(zip(meta["clip_key"], meta.k))
missing_rows = [r for r in rows if r not in vgg_rows]
assert not missing_rows, f"{len(missing_rows)} rows without a frame, e.g. {missing_rows[:3]}"
VGG = np.stack([vgg_rows[r] for r in rows]).astype(np.float32)
WES = np.stack([wes_rows[c] for c in meta["clip_key"]]).astype(np.float32)

# ---------------------------------------------------------------- checks
old_key = old_meta.file.str.replace("mp4/", "", regex=False).str.replace(".mp4", "", regex=False)
old_idx = {k: i for i, k in enumerate(old_key)}
shared = [(c, old_idx[c]) for c in clips if c in old_idx]
O = old_wes / np.linalg.norm(old_wes, axis=1, keepdims=True)
cos = np.array([wes_rows[c] @ O[j] for c, j in shared])
print(f"[check] wespeaker vs old 2,946-row set on {len(shared)} shared clips: min {cos.min():.4f} median {np.median(cos):.4f}", flush=True)
checks = {"wes_shared_clips": len(shared), "wes_cos_min": float(cos.min()), "wes_cos_median": float(np.median(cos)),
          "wes_pass": bool(len(shared) >= 100 and np.median(cos) >= 0.99)}

mvn = float(np.linalg.norm(VGG.mean(0)))
ids = meta.identity.values
C = {u: VGG[ids == u].mean(0) for u in np.unique(ids)}
same = np.mean([VGG[i] @ (C[ids[i]] / np.linalg.norm(C[ids[i]])) for i in range(len(VGG))])
rng = np.random.default_rng(0)
other = np.mean([VGG[i] @ (C[u] / np.linalg.norm(C[u])) for i in range(len(VGG))
                 for u in [rng.choice([x for x in C if x != ids[i]])]])
print(f"[check] vggface mean-vector norm {mvn:.3f}, same-id cos {same:.3f}, other-id cos {other:.3f}", flush=True)
checks.update({"vgg_mean_vec_norm": mvn, "vgg_same_id_cos": float(same), "vgg_other_id_cos": float(other),
               "vgg_pass": bool(mvn < 0.6 and same > other + 0.05)})
import json
(OUT / "checks.json").write_text(json.dumps(checks, indent=1))
print("[check] summary", checks, flush=True)

pd.DataFrame(VGG).to_parquet(OUT / "ext_vox2test_vggface_fc7_4096d.parquet", index=False)
pd.DataFrame(WES).to_parquet(OUT / "ext_vox2test_wespeaker_256d.parquet", index=False)
meta[["pair_id", "identity"]].to_parquet(OUT / "row_check.parquet", index=False)
print("[+] done in", round(time.time() - t0), "s:", sorted(p.name for p in OUT.iterdir()), flush=True)
