"""Kaggle GPU kernel: VoxCeleb2-dev face/voice embeddings + FLAG re-extraction with the same code.

Stage A (FLAG): every FLAG train/dev face and voice row (manifest order) through
  fnet   FaceNet InceptionResnetV1 (VGGFace2), full crop resized to 160, (x-0.5)/0.5
  age    nateraw/vit-age-classifier: CLS of last hidden state (768) + 9 logits
  clip   openai/clip-vit-large-patch14 image features (768)
  wes    WeSpeaker ResNet-293 LM ONNX, kaldi fbank 80 + CMN, full utterance
  ecapa  speechbrain/spkrec-ecapa-voxceleb, full utterance
and compares with the master embeddings (checks.json). Heads then use these consistent copies.
Stage B (VoxCeleb2 dev, HF ProgramComputer/voxceleb vox2_mp4_*.zip, CC-BY-4.0): for each dev
identity up to VIDEOS videos x 1 clip; mp4 bytes fetched with HTTP range reads (no full download);
16 kHz mono wav (max 20 s) + first 2 frames at 1 fps. Clips that VoxLingua107 LID calls Bengali are
dropped (ALLOW_BENGALI rule). Gender from vox2_meta.csv.
"""
import io
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

T_START = time.time()
BUDGET_S = float(os.environ.get("BUDGET_S", 8.5 * 3600))  # stop fetching new vox2 clips after this
VIDEOS = int(os.environ.get("VIDEOS", 4))
MAX_IDS = int(os.environ.get("MAX_IDS", 100000))
SMOKE = os.environ.get("SMOKE", "0") == "1"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.26.0", "speechbrain"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "facenet-pytorch"], check=False)

import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import torch
import torchaudio
from PIL import Image

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/tmp/v2")
WORK.mkdir(parents=True, exist_ok=True)
print("[*] device", DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)


def log(*a):
    print(f"[{time.time() - T_START:7.0f}s]", *a, flush=True)


# ============================================================ models
from facenet_pytorch import InceptionResnetV1
from transformers import CLIPModel, CLIPProcessor, ViTForImageClassification, ViTImageProcessor
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.inference.classifiers import EncoderClassifier as LIDClassifier

fnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEV)
age_proc = ViTImageProcessor.from_pretrained("nateraw/vit-age-classifier")
age_model = ViTForImageClassification.from_pretrained("nateraw/vit-age-classifier").eval().to(DEV)
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(DEV).half()
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(WORK / "ecapa"),
                                       run_opts={"device": str(DEV)})
lid = LIDClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa", savedir=str(WORK / "lid"),
                                 run_opts={"device": str(DEV)})
wes_path = WORK / "wespeaker_r293.onnx"
urllib.request.urlretrieve("https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/"
                           "voxceleb_resnet293_LM.onnx", wes_path)
so = ort.SessionOptions()
wes = ort.InferenceSession(str(wes_path), so, providers=[("CUDAExecutionProvider", {"gpu_mem_limit": 8 * 1024 ** 3}),
                                                        "CPUExecutionProvider"])
log("wespeaker providers", wes.get_providers())
if torch.cuda.is_available():
    assert "CUDAExecutionProvider" in wes.get_providers(), "ORT fell back to CPU"


@torch.no_grad()
def face_batch(imgs):
    """imgs: list of PIL RGB. Returns dict enc -> array."""
    x = torch.stack([torch.from_numpy(np.asarray(im.resize((160, 160), Image.BILINEAR), np.float32) / 255.0)
                     .permute(2, 0, 1) for im in imgs])
    f = fnet(((x - 0.5) / 0.5).to(DEV)).float().cpu().numpy()
    a_in = age_proc(images=imgs, return_tensors="pt")["pixel_values"].to(DEV)
    ao = age_model(pixel_values=a_in, output_hidden_states=True)
    cls = ao.hidden_states[-1][:, 0]
    cls_ln = age_model.vit.layernorm(ao.hidden_states[-1])[:, 0]
    c_in = clip_proc(images=imgs, return_tensors="pt")["pixel_values"].to(DEV).half()
    c = clip_model.visual_projection(clip_model.vision_model(pixel_values=c_in).pooler_output).float().cpu().numpy()
    return {"fnet": f, "age768": cls_ln.float().cpu().numpy(), "age768_raw": cls.float().cpu().numpy(),
            "age9": ao.logits.float().cpu().numpy(), "clip": c}


wes_cpu = ort.InferenceSession(str(wes_path), providers=["CPUExecutionProvider"])


def wes_embed(wav):
    fb = torchaudio.compliance.kaldi.fbank(wav * (1 << 15), num_mel_bins=80, frame_length=25, frame_shift=10,
                                           dither=0.0, sample_frequency=16000)
    fb = (fb - fb.mean(dim=0, keepdim=True)).unsqueeze(0).numpy()
    try:
        return wes.run(None, {wes.get_inputs()[0].name: fb})[0].squeeze().astype(np.float32)
    except Exception:  # GPU arena exhausted on a long clip: same graph on CPU
        torch.cuda.empty_cache()
        return wes_cpu.run(None, {wes_cpu.get_inputs()[0].name: fb})[0].squeeze().astype(np.float32)


@torch.no_grad()
def voice_one(wav, want_lid=False):
    out = {"wes": wes_embed(wav), "ecapa": ecapa.encode_batch(wav.to(DEV)).squeeze().float().cpu().numpy()}
    if want_lid:
        p = lid.classify_batch(wav[:, : 16000 * 10].to(DEV))
        out["lang"] = str(p[3][0])
    return out


def load_wav(p, max_s=None):
    sig, sr = torchaudio.load(str(p))
    sig = sig.mean(0, keepdim=True)
    if sr != 16000:
        sig = torchaudio.functional.resample(sig, sr, 16000)
    if max_s:
        sig = sig[:, : 16000 * max_s]
    return sig


# ============================================================ stage A: FLAG
master = next(p.parents[2] for p in Path("/kaggle/input").rglob("train_real_facenet_512d.parquet"))
MAN = next(p.parent for p in master.rglob("dev_gender_Bangla_test.txt"))
log("master at", master)
files = {}  # last four path components -> path
for p in Path("/kaggle/input").rglob("*"):
    if p.suffix in (".jpg", ".wav"):
        files.setdefault("/".join(p.parts[-4:]), p)


def find(suffix):
    return files["/".join(Path(suffix).parts[-4:])]


def manifest(stem):
    p = MAN / (f"{stem}_test.txt" if stem.startswith("dev_") else f"{stem}.txt")
    if stem.startswith("dev_"):
        return pd.read_csv(p, sep=" ", header=None, names=["pair_id", "voice", "face"])
    return pd.read_csv(p, sep=" ", header=None, names=["pair_id", "label", "voice", "face", "spk", "n"])


SPLITS = ["train_English", "dev_no_gender_English", "dev_no_gender_Bangla", "dev_gender_English", "dev_gender_Bangla"]
checks = {}
for stem in SPLITS if not SMOKE else SPLITS[:2]:
    log("stage A", stem)
    m = manifest(stem)
    track = "" if stem.startswith("train") else ("gender/" if stem.startswith("dev_gender") else "no_gender/")
    fpaths = [find(track + f) for f in m.face]
    vpaths = [find(track + v) for v in m.voice]
    if SMOKE:
        fpaths, vpaths = fpaths[:64], vpaths[:64]
    F = {}
    for i in range(0, len(fpaths), 64):
        r = face_batch([Image.open(p).convert("RGB") for p in fpaths[i:i + 64]])
        for k, v in r.items():
            F.setdefault(k, []).append(v)
    F = {k: np.concatenate(v) for k, v in F.items()}
    torch.cuda.empty_cache()
    V, cache = {}, {}
    for p in (vpaths if os.environ.get("FLAG_VOICES") == "1" else []):
        if p not in cache:
            cache[p] = voice_one(load_wav(p))
        for k, v in cache[p].items():
            V.setdefault(k, []).append(v)
    V = {k: np.stack(v) for k, v in V.items()}
    torch.cuda.empty_cache()
    split = "train_real" if stem.startswith("train") else stem
    for k, v in {**F, **V}.items():
        np.save(OUT / f"flag_{k}_{split}.npy", v.astype(np.float32))
    # consistency with master
    ref = {"fnet": ("face/facenet", "facenet_512d"), "age768": ("face/vit_age", "vit_age_768d"),
           "age768_raw": ("face/vit_age", "vit_age_768d"), "age9": ("face/vit_age", "vit_age_logits_9d"),
           "wes": ("voice/wespeaker", "wespeaker_full"), "ecapa": ("voice/ecapa", "ecapa_full")}
    for k, (fold, tail) in ref.items():
        mp = master / fold / f"{split}_{tail}.parquet"
        if not mp.exists() or (k not in F and k not in V):
            continue
        M = pd.read_parquet(mp).to_numpy(np.float32)[: len(F.get(k, V.get(k)))]
        X = F.get(k, V.get(k))
        if k == "age9":
            c = np.corrcoef(M.ravel(), X.ravel())[0, 1]
        else:
            c = float(np.median((M * X).sum(1) / (np.linalg.norm(M, axis=1) * np.linalg.norm(X, axis=1) + 1e-9)))
        checks[f"{split}:{k}"] = round(float(c), 4)
    log(stem, "done", {k: v for k, v in checks.items() if k.startswith(split)})
(OUT / "checks.json").write_text(json.dumps(checks, indent=1))

# ============================================================ stage B: VoxCeleb2 dev
BASE = "https://huggingface.co/datasets/ProgramComputer/voxceleb/resolve/main/vox2/"
sess = requests.Session()
_signed, _lock = {}, threading.Lock()


def signed(name, refresh=False):
    with _lock:
        if refresh or name not in _signed:
            r = sess.get(BASE + name, headers={"Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
            _signed[name] = r.headers.get("Location", BASE + name) if r.status_code in (301, 302, 303, 307, 308) \
                else BASE + name
        return _signed[name]


def get_range(name, a, b):
    for attempt in range(6):
        try:
            r = requests.get(signed(name, refresh=attempt > 0), headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code in (200, 206):
                return r.content if r.status_code == 206 else r.content[a:b + 1]
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"range fetch failed {name} {a}-{b}")


class RangeFile(io.RawIOBase):
    def __init__(self, name):
        self.name_ = name
        h = requests.get(signed(name), headers={"Range": "bytes=0-0"}, timeout=60)
        self.size = int(h.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        d = get_range(self.name_, self.pos, self.pos + n - 1)
        self.pos += len(d)
        return d

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def fetch_member(zname, zi):
    n = 30 + len(zi.orig_filename.encode()) + 256 + zi.compress_size
    raw = get_range(zname, zi.header_offset, zi.header_offset + n - 1)
    fn_len, ex_len = struct.unpack("<HH", raw[26:30])
    start = 30 + fn_len + ex_len
    data = raw[start:start + zi.compress_size]
    if len(data) < zi.compress_size:
        data += get_range(zname, zi.header_offset + start + len(data), zi.header_offset + start + zi.compress_size - 1)
    if zi.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data)
    return data


meta_csv = pd.read_csv(io.StringIO(requests.get(BASE + "vox2_meta.csv", timeout=60).content.decode("utf-8-sig")))
meta_csv.columns = [c.strip() for c in meta_csv.columns]
meta_csv = meta_csv.apply(lambda c: c.str.strip())
gender_of = dict(zip(meta_csv["VoxCeleb2 ID"], meta_csv["Gender"]))
dev_ids = set(meta_csv.loc[meta_csv["Set"] == "dev", "VoxCeleb2 ID"])
log("vox2 meta", len(meta_csv), "dev ids", len(dev_ids))

clips = {}  # id -> video -> list of (zname, zinfo)
for zname in [f"vox2_mp4_{i}.zip" for i in range(1, 7)]:
    log("indexing", zname)
    try:
        rf = RangeFile(zname)
        log("  size", rf.size, "url", signed(zname)[:80])
        zf = zipfile.ZipFile(rf)
    except Exception as e:
        log("cannot index", zname, e)
        continue
    n0 = 0
    for zi in zf.infolist():
        if not zi.filename.endswith(".mp4"):
            continue
        p = Path(zi.filename).parts
        ident, video = p[-3], p[-2]
        if ident not in dev_ids:
            continue
        clips.setdefault(ident, {}).setdefault(video, []).append((zname, zi))
        n0 += 1
    log("indexed", zname, n0, "dev mp4; ids so far", len(clips))
    if SMOKE:
        break

rng = random.Random(0)
ids = sorted(clips)
rng.shuffle(ids)
ids = ids[: (8 if SMOKE else MAX_IDS)]
jobs = []
for ident in ids:
    vids = sorted(clips[ident])
    rng.shuffle(vids)
    for v in vids[:VIDEOS]:
        zname, zi = rng.choice(sorted(clips[ident][v], key=lambda t: t[1].filename))
        jobs.append((ident, v, Path(zi.filename).stem, zname, zi))
log("jobs", len(jobs), "clips over", len(ids), "ids")


def prep(job):
    ident, v, c, zname, zi = job
    if time.time() - T_START > BUDGET_S:
        return None
    d = WORK / "clips" / f"{ident}_{v}_{c}"
    d.mkdir(parents=True, exist_ok=True)
    mp4 = d / "a.mp4"
    mp4.write_bytes(fetch_member(zname, zi))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-ac", "1", "-ar", "16000", "-t", "20",
                    str(d / "a.wav")], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", "fps=1", "-frames:v", "2",
                    "-q:v", "4", str(d / "f_%02d.jpg")], check=True)
    mp4.unlink()
    return job, d


rows, FB, VB = [], {}, {}
pending_imgs, pending_rows = [], []
dropped_bn = 0
t0 = time.time()


def flush_faces():
    if not pending_imgs:
        return
    r = face_batch(pending_imgs)
    for k, v in r.items():
        FB.setdefault(k, []).append(v)
    rows.extend(pending_rows)
    pending_imgs.clear()
    pending_rows.clear()


with ThreadPoolExecutor(16) as ex:
    futs = [ex.submit(prep, j) for j in jobs]
    for i, fu in enumerate(as_completed(futs)):
        try:
            res = fu.result()
        except Exception as e:
            log("clip failed", e)
            continue
        if res is None:
            continue
        (ident, v, c, zname, zi), d = res
        try:
            wav = load_wav(d / "a.wav", 20)
            vo = voice_one(wav, want_lid=True)
        except Exception as e:
            log("voice failed", ident, v, c, e)
            continue
        if vo["lang"].split(":")[0].strip().lower() in {"bn", "bengali"}:
            dropped_bn += 1
            continue
        frames = sorted(d.glob("f_*.jpg"))
        for k, fp in enumerate(frames):
            pending_imgs.append(Image.open(fp).convert("RGB"))
            pending_rows.append({"pair_id": f"vox2dev:{ident}:{v}:{c}:{k}", "identity": f"vox2dev_{ident}",
                                 "gender": gender_of.get(ident, "?"), "video": v, "lang": vo["lang"],
                                 "dur": wav.shape[1] / 16000})
            for kk in ("wes", "ecapa"):
                VB.setdefault(kk, []).append(vo[kk])
        if len(pending_imgs) >= 128:
            flush_faces()
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
        if i % 500 == 0:
            log(f"{i}/{len(jobs)} clips, {len(rows) + len(pending_rows)} rows, dropped_bn {dropped_bn}, "
                f"{(i + 1) / (time.time() - t0):.1f} clips/s")
flush_faces()

meta = pd.DataFrame(rows)
meta.to_parquet(OUT / "vox2dev_meta.parquet", index=False)
for k, v in FB.items():
    np.save(OUT / f"vox2dev_{k}.npy", np.concatenate(v).astype(np.float32))
for k, v in VB.items():
    np.save(OUT / f"vox2dev_{k}.npy", np.stack(v).astype(np.float32))
checks.update({"vox2dev_rows": len(meta), "vox2dev_ids": int(meta.identity.nunique()) if len(meta) else 0,
               "dropped_bengali": dropped_bn, "secs": round(time.time() - T_START)})
(OUT / "checks.json").write_text(json.dumps(checks, indent=1))
log("DONE", checks)
