"""Every face and voice encoder used anywhere in the repo, batched on the GPU.

Inputs come prepared by the CPU workers (tailor.media): aligned 112 crops, 224/160 resized loose
images, voice segments and their fbank features. Recipes (identical for every split):

  vggface_fc7    organiser recipe: loose image, PIL RGB resize 224, BGR minus VGG means, fc7 ReLU
  facenet        nym recipe: loose image, PIL resize (160,160) bilinear, (x-0.5)/0.5,
                 InceptionResnetV1 (facenet-pytorch 'vggface2'), L2; fp32
  arcface_r50    SKT recipe: SCRFD 5-point norm_crop 112, insightface buffalo_l w600k_r50, flip TTA
  arcface_r100   same, antelopev2 glintr100
  adaface_ir101  same crop, CVLFace AdaFace IR-101 WebFace12M, flip TTA
  adaface_ir50   same crop, CVLFace AdaFace IR-50 WebFace4M, flip TTA
  face_attr      insightface buffalo_l genderage on the detected box: (p_male, age)   [CPU worker]
  face_quality   det_score, box_size, blur_lapvar, yaw_proxy                         [CPU worker]
  wespeaker_r293/_r34  the pinned WeSpeaker ONNX graphs converted to torch (onnx2torch, same
                 weights), run in fp16; input = kaldi fbank of each canonical segment
  ecapa_sb (+ecapa_sb_pool 6144), fp32; wavlm_sv, fp16
                 segments: VAD, <= 6 s whole (0.1 s quantised), else 3 s / 1.5 s windows;
                 clip = L2(mean of L2 segment embeddings)
  ecapa_org      organiser recipe (yangwang825/ecapa-tdnn-vox2): whole clip, no VAD, padded batches
                 of 8 sorted by length with relative lengths, no embedding normalisation
  lid            speechbrain VoxLingua107 ECAPA on the whole clip, padded batches with relative
                 lengths (only to drop Bengali from external data)
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

FACE_OUTPUTS = ("vggface_fc7", "facenet", "arcface_r50", "arcface_r100", "adaface_ir101", "adaface_ir50", "face_attr", "face_quality")
VOICE_OUTPUTS = ("wespeaker_r293", "wespeaker_r34", "ecapa_sb", "ecapa_sb_pool", "wavlm_sv", "ecapa_org")

ADAFACE_IR50 = ("minchul/cvlface_adaface_ir50_webface4m", "60a65befbcf7e19284c4f3ac730f56867ed29594")
ECAPA_ORG = ("yangwang825/ecapa-tdnn-vox2", "c605f57148d4e910d4241eec714d7bc948220adb")
LID = "speechbrain/lang-id-voxlingua107-ecapa"
FACENET_WEIGHTS = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
SEG_BATCH = 32
DEVICE = "cuda"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, np.float32))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cap_gpu_memory(fraction: float = 0.85) -> None:
    """Fail with an OOM error instead of letting WSL page GPU memory to system RAM."""
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction)


def cache_dir() -> str:
    d = os.environ.get("TAILOR_MODELS", os.path.expanduser("~/.cache/tailor_models"))
    os.makedirs(d, exist_ok=True)
    return d


def groups_by_len(lengths: list[int]) -> list[list[int]]:
    """Indices grouped by exact length, chunked to SEG_BATCH."""
    g: dict[int, list[int]] = defaultdict(list)
    for i, n in enumerate(lengths):
        g[n].append(i)
    return [idx[j : j + SEG_BATCH] for idx in g.values() for j in range(0, len(idx), SEG_BATCH)]


def sorted_batches(lengths: list[int], size: int, max_padded: int | None = None) -> list[list[int]]:
    """Indices sorted by length, packed into batches of at most `size` items and (if given) at
    most `max_padded` padded samples (batch size x longest item). A single item is always allowed."""
    order = np.argsort(lengths, kind="stable").tolist()
    out: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) >= size or (max_padded is not None and (len(cur) + 1) * lengths[i] > max_padded)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------------------------
class AdaFaceCVL:
    """CVLFace AdaFace checkpoint from the author's HF repo (pinned revision); flip TTA."""

    def __init__(self, repo: str, revision: str):
        import torch
        from huggingface_hub import snapshot_download
        from omegaconf import OmegaConf

        path = snapshot_download(repo, revision=revision)
        cwd = os.getcwd()
        os.chdir(path)
        sys.path.insert(0, path)
        try:
            for m in [m for m in list(sys.modules) if m == "models" or m.startswith("models.")]:
                del sys.modules[m]  # both AdaFace repos ship a top-level `models` package
            from models import get_model

            model = get_model(OmegaConf.load("pretrained_model/model.yaml"))
            model.load_state_dict_from_path("pretrained_model/model.pt")
        finally:
            os.chdir(cwd)
            sys.path.remove(path)
        self.model, self.torch = model.to(DEVICE).eval(), torch

    def _embed(self, crops_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = crops_bgr[:, :, :, ::-1].astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - 0.5) / 0.5).transpose(0, 3, 1, 2).copy()).to(DEVICE)
        with torch.no_grad():
            out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.float().cpu().numpy()

    def __call__(self, crops_bgr: np.ndarray) -> np.ndarray:
        return l2n(l2n(self._embed(crops_bgr)) + l2n(self._embed(crops_bgr[:, :, ::-1])))


class FaceGPU:
    def __init__(self):
        import torch
        import urllib.request

        from facenet_pytorch import InceptionResnetV1

        from concurrent.futures import ThreadPoolExecutor

        from flag.features.face import (
            ADAFACE_REPO,
            ADAFACE_REVISION,
            INSIGHTFACE_RELEASE,
            AdaFaceRecognizer,
            Aligner,
            GenderAge,
            InsightFaceRecognizer,
        )
        from flag.features.vggface import WEIGHTS_URL, load_vggface

        self.torch = torch
        self.aligner, self.ga = Aligner(), GenderAge()
        self.pool = ThreadPoolExecutor(6)  # ORT releases the GIL: overlap per-image detection
        h5 = os.path.join(cache_dir(), "vgg_face_weights.h5")
        if not os.path.exists(h5):
            urllib.request.urlretrieve(WEIGHTS_URL, h5 + ".part")
            os.replace(h5 + ".part", h5)
        trunk, top = load_vggface(h5)
        self.vgg = torch.nn.Sequential(trunk, top).to(DEVICE).eval()
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
        self.rec = {
            "arcface_r50": InsightFaceRecognizer("buffalo_l", "w600k_r50"),
            "arcface_r100": InsightFaceRecognizer("antelopev2", "glintr100"),
            "adaface_ir101": AdaFaceRecognizer(DEVICE),
            "adaface_ir50": AdaFaceCVL(*ADAFACE_IR50),
        }
        crop = "SCRFD det_10g on 2x upscale of 56px-padded image; norm_crop 112 (5-point); flip TTA"
        self.meta = {
            "vggface_fc7": {"checkpoint": WEIGHTS_URL, "training_data": "VGG Face dataset", "preprocessing": "organiser load_img: PIL RGB resize 224 (PIL default filter), RGB->BGR, minus VGG-Face means; fc7 after ReLU; fp32"},
            "facenet": {"checkpoint": FACENET_WEIGHTS, "training_data": "VGGFace2", "preprocessing": "nym recipe: loose image PIL resize (160,160) bilinear, (x-0.5)/0.5; L2; fp32"},
            "arcface_r50": {"checkpoint": "insightface buffalo_l/w600k_r50.onnx", "source": INSIGHTFACE_RELEASE.format("buffalo_l"), "training_data": "WebFace600K", "preprocessing": crop},
            "arcface_r100": {"checkpoint": "insightface antelopev2/glintr100.onnx", "source": INSIGHTFACE_RELEASE.format("antelopev2"), "training_data": "Glint360K", "preprocessing": crop},
            "adaface_ir101": {"checkpoint": f"hf:{ADAFACE_REPO}@{ADAFACE_REVISION}", "training_data": "WebFace12M", "preprocessing": crop},
            "adaface_ir50": {"checkpoint": f"hf:{ADAFACE_IR50[0]}@{ADAFACE_IR50[1]}", "training_data": "WebFace4M", "preprocessing": crop},
            "face_attr": {"checkpoint": "insightface buffalo_l/genderage.onnx", "columns": ["p_male", "age"]},
            "face_quality": {"detector": "buffalo_l det_10g", "columns": ["det_score", "box_size", "blur_lapvar", "yaw_proxy"]},
        }

    def _detect(self, bgr: np.ndarray) -> dict:
        from flag.features.face import quality

        det = self.aligner(bgr)
        q = quality(det)
        return {
            "crop": det.aligned,
            "attr": np.array(self.ga(bgr, det.bbox), np.float32),
            "qual": np.nan_to_num(np.array([q["det_score"], q["box_size"], q["blur_lapvar"], q["yaw_proxy"]], np.float32)),
            "aligned": bool(det.ok),
        }

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        """Adds 'aligned' to each item; returns encoder -> (B, d)."""
        from flag.features.vggface import BGR_MEANS

        torch = self.torch
        dets = TIMER("detect", lambda: list(self.pool.map(self._detect, [it["bgr"] for it in items])))
        for it, d in zip(items, dets, strict=True):
            it.update(d)
        out: dict[str, np.ndarray] = {}
        vgg = np.stack([it["vgg"] for it in items]).astype(np.float32)[..., ::-1] - BGR_MEANS
        fn = np.stack([it["fn"] for it in items]).astype(np.float32) / 255.0
        crops = np.stack([it["crop"] for it in items])
        fn = (fn - 0.5) / 0.5
        v, f = [], []
        torch.cuda.synchronize()
        import time as _t

        t0 = _t.time()
        with torch.no_grad():
            for i in range(0, len(items), 64):
                x = torch.from_numpy(vgg[i : i + 64].transpose(0, 3, 1, 2).copy()).to(DEVICE)
                v.append(self.vgg(x).float().cpu().numpy())
                x = torch.from_numpy(fn[i : i + 64].transpose(0, 3, 1, 2).copy()).to(DEVICE)
                f.append(self.facenet(x).float().cpu().numpy())
        out["vggface_fc7"], out["facenet"] = np.concatenate(v), l2n(np.concatenate(f))
        TIMER.t["vgg+facenet"] += _t.time() - t0
        for n, r in self.rec.items():
            out[n] = TIMER(n, lambda r=r: np.concatenate([r(crops[i : i + 128]) for i in range(0, len(crops), 128)]))
        out["face_attr"] = np.stack([it["attr"] for it in items])
        out["face_quality"] = np.stack([it["qual"] for it in items])
        return out


# ---------------------------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------------------------
class WeSpeakerTorch:
    """The pinned WeSpeaker ONNX graph converted with onnx2torch (identical weights), fp16."""

    def __init__(self, name: str):
        import onnx
        import torch
        from huggingface_hub import hf_hub_download
        from onnx2torch import convert

        from flag.features.voice import WESPEAKER

        repo, rev, fname = WESPEAKER[name]
        path = hf_hub_download(repo, fname, revision=rev)
        self.model = convert(onnx.load(path)).eval().to(DEVICE).half()
        self.torch = torch
        self.meta = {"checkpoint": f"hf:{repo}@{rev}/{fname}", "training_data": "VoxCeleb2 dev (5,994 speakers)",
                     "runtime": "onnx2torch conversion of the ONNX graph, fp16"}

    def __call__(self, fbanks: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(fbanks)
        for part in groups_by_len([len(f) for f in fbanks]):
            x = torch.from_numpy(np.stack([fbanks[i] for i in part])).to(DEVICE).half()
            with torch.no_grad():
                e = self.model(x).float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out


class EcapaSB:
    def __init__(self):
        from flag.features.voice import EcapaSpeechBrain

        self.e = EcapaSpeechBrain(DEVICE)
        self.meta = dict(self.e.meta)

    def __call__(self, segs: list[np.ndarray]) -> tuple[list, list]:
        torch = self.e.torch
        emb: list = [None] * len(segs)
        pool: list = [None] * len(segs)
        for part in groups_by_len([len(s) for s in segs]):
            with torch.no_grad():
                e = self.e.enc.encode_batch(torch.from_numpy(np.stack([segs[i] for i in part])))
            e = e.reshape(len(part), -1).float().cpu().numpy()
            p = self.e._pool.reshape(len(part), -1).float().cpu().numpy()
            for k, i in enumerate(part):
                emb[i], pool[i] = e[k], p[k]
        return emb, pool


class WavLM:
    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        from flag.features.voice import WAVLM_SV

        self.fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV)
        self.model = WavLMForXVector.from_pretrained(WAVLM_SV).to(DEVICE).eval().half()
        self.torch = torch
        self.meta = {"checkpoint": f"hf:{WAVLM_SV}", "training_data": "WavLM Base+ pretraining (Libri-Light, GigaSpeech, VoxPopuli English); x-vector head fine-tuned on VoxCeleb1", "runtime": "fp16"}

    def __call__(self, segs: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(segs)
        for part in groups_by_len([len(s) for s in segs]):
            inp = self.fe([segs[i] for i in part], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                e = self.model(input_values=inp["input_values"].to(DEVICE).half()).embeddings.float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out


def _padded(wavs: list[np.ndarray], idx: list[int]):
    import torch

    lens = torch.tensor([len(wavs[i]) for i in idx], dtype=torch.float)
    m = int(lens.max())
    b = torch.zeros(len(idx), m)
    for j, i in enumerate(idx):
        b[j, : len(wavs[i])] = torch.from_numpy(wavs[i])
    return b, lens / m


class EcapaOrg:
    """Organiser ECAPA (yangwang825/ecapa-tdnn-vox2) exactly as their extractor calls it."""

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from speechbrain.inference.interfaces import Pretrained

        class Encoder(Pretrained):
            MODULES_NEEDED = ["compute_features", "mean_var_norm", "embedding_model"]

            def encode_batch(self, wavs, wav_lens):
                wavs, wav_lens = wavs.to(self.device).float(), wav_lens.to(self.device)
                feats = self.mods.compute_features(wavs)
                feats = self.mods.mean_var_norm(feats, wav_lens)
                return self.mods.embedding_model(feats, wav_lens)

        src = snapshot_download(ECAPA_ORG[0], revision=ECAPA_ORG[1])
        self.enc = Encoder.from_hparams(source=src, savedir=os.path.join(cache_dir(), "ecapa_org"), run_opts={"device": DEVICE})
        self.torch = torch
        self.meta = {"checkpoint": f"hf:{ECAPA_ORG[0]}@{ECAPA_ORG[1]}", "training_data": "VoxCeleb2 dev",
                     "preprocessing": "organiser recipe: whole clip, no VAD, padded batches of 8 sorted by length with relative lengths, no normalisation"}

    def __call__(self, wavs: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(wavs), 192), np.float32)
        for idx in sorted_batches([len(w) for w in wavs], 8, max_padded=240 * 16000):
            b, rel = _padded(wavs, idx)
            with self.torch.no_grad():
                out[idx] = self.enc.encode_batch(b, rel).reshape(len(idx), -1).float().cpu().numpy()
        return out


class LangId:
    def __init__(self):
        import torch
        from speechbrain.inference.classifiers import EncoderClassifier

        self.clf = EncoderClassifier.from_hparams(source=LID, savedir=os.path.join(cache_dir(), "lid"), run_opts={"device": DEVICE})
        self.torch = torch
        enc = self.clf.hparams.label_encoder
        self.labels = [enc.ind2lab[i] for i in range(len(enc.ind2lab))]
        bn = [i for i, lab in enumerate(self.labels) if lab.split(":")[0].strip().lower() in {"bn", "bengali"}]
        if len(bn) != 1:
            raise RuntimeError(f"Bengali label not found uniquely in LID labels: {bn}")
        self.bn = bn[0]

    def __call__(self, wavs: list[np.ndarray]) -> list[tuple[str, float]]:
        """(top-1 label, P(Bengali)) per clip."""
        res: list = [None] * len(wavs)
        for idx in sorted_batches([len(w) for w in wavs], 16, max_padded=120 * 16000):
            b, rel = _padded(wavs, idx)
            with self.torch.no_grad():
                logp = self.clf.classify_batch(b, rel)[0]
            p = logp.exp().float().cpu().numpy()
            for k, i in enumerate(idx):
                res[i] = (self.labels[int(p[k].argmax())], float(p[k, self.bn]))
        return res


class Timer:
    """Accumulated wall time per component (synchronises CUDA so GPU work is attributed)."""

    def __init__(self):
        self.t: dict[str, float] = defaultdict(float)

    def __call__(self, name, fn, *a):
        import time

        import torch

        t0 = time.time()
        r = fn(*a)
        torch.cuda.synchronize()
        self.t[name] += time.time() - t0
        return r


TIMER = Timer()


class VoiceGPU:
    def __init__(self):
        self.r293 = WeSpeakerTorch("wespeaker_r293")
        self.r34 = WeSpeakerTorch("wespeaker_r34")
        self.ecapa = EcapaSB()
        self.wavlm = WavLM()
        self.org = EcapaOrg()
        self.meta = {
            "wespeaker_r293": self.r293.meta,
            "wespeaker_r34": self.r34.meta,
            "ecapa_sb": self.ecapa.meta,
            "ecapa_sb_pool": {**self.ecapa.meta, "layer": "asp_bn output (pooled statistics, 6144-d)"},
            "wavlm_sv": self.wavlm.meta,
            "ecapa_org": self.org.meta,
        }

    def __call__(self, items: list[dict]) -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
        """name -> (clip embeddings (B, d), per-item segment embeddings (k_i, d); [] if none)."""
        segs, fb, owner = [], [], []
        for bi, it in enumerate(items):
            segs.extend(it["segs"])
            fb.extend(it["fbank"])
            owner.extend([bi] * len(it["segs"]))
        owner = np.asarray(owner)
        raw = {"wespeaker_r293": TIMER("r293", self.r293, fb), "wespeaker_r34": TIMER("r34", self.r34, fb),
               "wavlm_sv": TIMER("wavlm", self.wavlm, segs)}
        raw["ecapa_sb"], raw["ecapa_sb_pool"] = TIMER("ecapa_sb", self.ecapa, segs)
        out = {}
        for n, seg_emb in raw.items():
            w = l2n(np.stack(seg_emb))
            wins = [w[owner == bi] for bi in range(len(items))]
            clips = np.concatenate([l2n(x.mean(0)) for x in wins])
            out[n] = (clips, wins if n != "ecapa_sb_pool" else [])
        out["ecapa_org"] = (TIMER("ecapa_org", self.org, [it["wav"] for it in items]), [])
        return out
