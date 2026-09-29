"""Voice loading, VAD, windowing and speaker encoders (runs on Kaggle GPU).

Clip handling: Silero VAD keeps speech regions (fallback to the full clip if < 1 s of speech remains).
Clips <= 6 s are embedded whole. Longer clips are split into 3 s windows with a 1.5 s hop, each
window is embedded, and the clip embedding is the L2-normalised mean of the window embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flag.features.gpu import check_session, preload

SR = 16000
MIN_SPEECH_S = 1.0
WHOLE_MAX_S = 6.0
WIN_S = 3.0
HOP_S = 1.5
MAX_BATCH = (
    16  # windows per forward pass; an 80 s clip has ~53 windows (ResNet-293 ran out of GPU memory)
)
ORT_CUDA_OPTIONS = {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 6 * 1024**3}


def chunks(items: list, size: int = MAX_BATCH) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


WESPEAKER = {
    "wespeaker_r293": (
        "Wespeaker/wespeaker-voxceleb-resnet293-LM",
        "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
        "voxceleb_resnet293_LM.onnx",
    ),
    "wespeaker_r34": (
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "f0c48c298fd835726c27956a5d617bad7115627e",
        "voxceleb_resnet34_LM.onnx",
    ),
}
ECAPA_SB = "speechbrain/spkrec-ecapa-voxceleb"
WAVLM_SV = "microsoft/wavlm-base-plus-sv"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_wav(path: str) -> tuple[np.ndarray, dict]:
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    info = {"sr": sr, "channels": y.shape[1], "resampled": False}
    y = y.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio

        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
        info["resampled"] = True
    return y, info


class Vad:
    def __init__(self):
        from silero_vad import get_speech_timestamps, load_silero_vad

        self.model = load_silero_vad()
        self.get_ts = get_speech_timestamps

    def __call__(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        import torch

        ts = self.get_ts(torch.from_numpy(y), self.model, sampling_rate=SR)
        speech = np.concatenate([y[t["start"] : t["end"]] for t in ts]) if ts else y[:0]
        kept = len(speech) / SR
        if kept < MIN_SPEECH_S:
            return y, kept
        return speech, kept


def windows(y: np.ndarray) -> list[np.ndarray]:
    if len(y) <= WHOLE_MAX_S * SR:
        return [y]
    w, h = int(WIN_S * SR), int(HOP_S * SR)
    starts = list(range(0, len(y) - w + 1, h))
    if starts[-1] + w < len(y):
        starts.append(len(y) - w)
    return [y[s : s + w] for s in starts]


@dataclass
class ClipEmbedding:
    clip: np.ndarray  # (d,) L2-normalised mean over windows
    windows: np.ndarray  # (k, d) per-window embeddings (L2-normalised)


class WeSpeakerOnnx:
    def __init__(self, name: str):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        repo, rev, fname = WESPEAKER[name]
        self.path = hf_hub_download(repo, fname, revision=rev)
        self.meta = {
            "checkpoint": f"hf:{repo}@{rev}/{fname}",
            "training_data": "VoxCeleb2 dev (5,994 speakers)",
        }
        preload()
        self.sess = ort.InferenceSession(
            self.path,
            providers=[("CUDAExecutionProvider", ORT_CUDA_OPTIONS), "CPUExecutionProvider"],
        )
        check_session(self.sess, fname)

    @staticmethod
    def fbank(y: np.ndarray) -> np.ndarray:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        wav = torch.from_numpy(y).unsqueeze(0) * (1 << 15)
        mat = kaldi.fbank(
            wav,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=SR,
            window_type="hamming",
            use_energy=False,
        )
        return (mat - mat.mean(dim=0)).numpy()

    def __call__(self, segs: list[np.ndarray]) -> ClipEmbedding:
        feats = [self.fbank(s) for s in segs]
        if len({f.shape[0] for f in feats}) == 1:
            out = np.concatenate(
                [self.sess.run(["embs"], {"feats": np.stack(c)})[0] for c in chunks(feats)]
            )
        else:
            out = np.concatenate([self.sess.run(["embs"], {"feats": f[None]})[0] for f in feats])
        w = l2n(out)
        return ClipEmbedding(l2n(w.mean(0))[0], w)


class EcapaSpeechBrain:
    """speechbrain ECAPA (192-d) plus the pooled statistics before the final layer (6144-d)."""

    def __init__(self, device: str = "cuda"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        import os

        self.torch = torch
        savedir = os.environ.get("FLAG_SB_SAVEDIR", "/kaggle/working/sb_ecapa")
        self.enc = EncoderClassifier.from_hparams(
            source=ECAPA_SB, savedir=savedir, run_opts={"device": device}
        )
        self.meta = {
            "checkpoint": f"hf:{ECAPA_SB}",
            "training_data": "VoxCeleb1 + VoxCeleb2 (speechbrain model card)",
        }
        self._pool = None
        self.enc.mods.embedding_model.asp_bn.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self._pool = out.detach()

    def __call__(self, segs: list[np.ndarray]) -> tuple[ClipEmbedding, ClipEmbedding]:
        torch = self.torch
        es, ps = [], []
        for c in chunks(segs):  # windows of one clip share a length, so they batch
            with torch.no_grad():
                e = self.enc.encode_batch(torch.from_numpy(np.stack(c)))
            es.append(e.reshape(len(c), -1).float().cpu().numpy())
            ps.append(self._pool.reshape(len(c), -1).float().cpu().numpy())
        e, p = l2n(np.concatenate(es)), l2n(np.concatenate(ps))
        return ClipEmbedding(l2n(e.mean(0))[0], e), ClipEmbedding(l2n(p.mean(0))[0], p)


class WavLMSV:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.torch = torch
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV)
        self.model = WavLMForXVector.from_pretrained(WAVLM_SV).to(device).eval()
        self.meta = {
            "checkpoint": f"hf:{WAVLM_SV}",
            "training_data": "WavLM Base+ pretraining (Libri-Light, GigaSpeech, VoxPopuli English); x-vector head fine-tuned on VoxCeleb1",
        }

    def __call__(self, segs: list[np.ndarray]) -> ClipEmbedding:
        torch = self.torch
        outs = []
        for c in chunks(segs):
            inp = self.fe(list(c), sampling_rate=SR, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outs.append(self.model(**inp).embeddings.float().cpu().numpy())
        w = l2n(np.concatenate(outs))
        return ClipEmbedding(l2n(w.mean(0))[0], w)


# ---------------------------------------------------------------------------
# Acoustic shift for validation protocol v2 (proxy for the unheard condition).
# ---------------------------------------------------------------------------
SHIFT_KINDS = ("telephone", "codec", "noise", "reverb")


def _telephone(y: np.ndarray, rng) -> np.ndarray:
    from scipy.signal import butter, resample_poly, sosfilt

    sos = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
    narrow = resample_poly(sosfilt(sos, y), 1, 2)  # 8 kHz and back
    return resample_poly(narrow, 2, 1)[: len(y)].astype(np.float32)


def _codec(y: np.ndarray, rng) -> np.ndarray:
    import os
    import subprocess
    import tempfile

    import soundfile as sf

    kbps = int(rng.choice([16, 24, 32]))
    with tempfile.TemporaryDirectory() as d:
        src, enc, dst = (os.path.join(d, n) for n in ("in.wav", "x.mp3", "out.wav"))
        sf.write(src, y, SR)
        q = ["-loglevel", "error", "-y"]
        subprocess.run(["ffmpeg", *q, "-i", src, "-b:a", f"{kbps}k", enc], check=True)
        subprocess.run(["ffmpeg", *q, "-i", enc, "-ar", str(SR), "-ac", "1", dst], check=True)
        out, _ = sf.read(dst, dtype="float32")
    return np.pad(out, (0, max(0, len(y) - len(out))))[: len(y)]


def _noise(y: np.ndarray, rng) -> np.ndarray:
    snr_db = rng.uniform(5, 15)
    p = float(np.mean(y**2)) + 1e-12
    return (y + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(y))).astype(np.float32)


def _reverb(y: np.ndarray, rng) -> np.ndarray:
    from scipy.signal import fftconvolve

    rt60 = rng.uniform(0.3, 0.8)
    t = np.arange(int(rt60 * SR)) / SR
    rir = rng.normal(0, 1, len(t)) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    out = fftconvolve(y, rir / np.abs(rir).sum() * 4)[: len(y)]
    return (out * (np.abs(y).max() / max(np.abs(out).max(), 1e-9))).astype(np.float32)


_SHIFT_FNS = {"telephone": _telephone, "codec": _codec, "noise": _noise, "reverb": _reverb}


def degrade(y: np.ndarray, sha1: str) -> tuple[np.ndarray, str]:
    """One or two degradations chosen deterministically from the file hash."""
    rng = np.random.default_rng(int(sha1[:12], 16))
    kinds = list(rng.choice(SHIFT_KINDS, int(rng.integers(1, 3)), replace=False))
    for k in kinds:
        y = _SHIFT_FNS[k](y, rng)
    return y.astype(np.float32), "+".join(kinds)
