"""Per-item CPU work, run in worker processes: decoding, image resizing, VAD + windowing, fbank
features.

Images: PIL RGB, as the organiser extractor loads them. Audio: 16 kHz mono float32.
mp4 (VoxCeleb2): decoded in-process with PyAV from the zip member bytes; the face is the middle
video frame, the voice is the whole audio track resampled to 16 kHz mono (libswresample).

Canonical voice segments (tailor recipe v0): Silero VAD (flag.features.voice.Vad), clips <= 6 s
whole, else 3 s windows / 1.5 s hop (flag.features.voice.windows). Whole segments are centre-trimmed
to a multiple of 0.1 s (at most 0.1 s removed) so that segments of different clips share lengths
and batch without padding.

Faces: workers only resize; SCRFD detection + 5-point alignment + genderage run exactly as
flag.features.face (GPU) in the main process.
"""

from __future__ import annotations

import io
import os

import numpy as np

SR = 16000
QUANTUM = 1600  # 0.1 s
_VAD = None


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def load_image_file(path) -> np.ndarray:
    with open(path, "rb") as fh:
        return load_image_bytes(fh.read())


def load_image_bytes(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_audio_file(path) -> np.ndarray:
    with open(path, "rb") as fh:
        return load_audio_bytes(fh.read())


def load_audio_bytes(data: bytes) -> np.ndarray:
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio

        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    return np.ascontiguousarray(y, dtype=np.float32)


def decode_mp4(data: bytes, want_face: bool = True, want_voice: bool = True) -> dict:
    """{'rgb': middle frame (H, W, 3) uint8, 'n_frames'} and/or {'wav': 16 kHz mono float32, 'dur'}."""
    import av

    out: dict = {}
    if want_face:
        with av.open(io.BytesIO(data)) as c:
            frames = list(c.decode(c.streams.video[0]))
            if not frames:
                raise ValueError("no video frames")
            out["n_frames"] = len(frames)
            out["rgb"] = frames[len(frames) // 2].to_ndarray(format="rgb24")
    if want_voice:
        with av.open(io.BytesIO(data)) as c:
            if not c.streams.audio:
                raise ValueError("no audio stream")
            rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            chunks = []
            for fr in c.decode(c.streams.audio[0]):
                chunks.extend(r.to_ndarray().reshape(-1) for r in rs.resample(fr))
            chunks.extend(r.to_ndarray().reshape(-1) for r in rs.resample(None))
        y = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
        if len(y) < SR // 2:
            raise ValueError(f"audio too short: {len(y)} samples")
        out["wav"], out["dur"] = y, len(y) / SR
    return out


# ---------------------------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------------------------
def quantise(seg: np.ndarray) -> np.ndarray:
    n = (len(seg) // QUANTUM) * QUANTUM
    if n == 0 or n == len(seg):
        return seg
    s = (len(seg) - n) // 2
    return seg[s : s + n]


def canonical_segments(y: np.ndarray) -> tuple[list[np.ndarray], dict]:
    global _VAD
    import torch

    from flag.features.voice import Vad, windows

    if _VAD is None:
        torch.set_num_threads(1)
        _VAD = Vad()
    speech, kept = _VAD(y)
    segs = [quantise(s) for s in windows(speech)]
    return segs, {"dur": len(y) / SR, "speech": kept, "n_win": len(segs)}


def fbank(seg: np.ndarray) -> np.ndarray:
    """WeSpeaker input (flag.features.voice.WeSpeakerOnnx.fbank), float32 (T, 80)."""
    from flag.features.voice import WeSpeakerOnnx

    return WeSpeakerOnnx.fbank(seg).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Face (detection runs on the GPU in the main process; workers only resize)
# ---------------------------------------------------------------------------------------------
def face_prep(rgb: np.ndarray) -> dict:
    from PIL import Image

    im = Image.fromarray(rgb)
    return {
        "bgr": np.ascontiguousarray(rgb[:, :, ::-1]),  # loose image for SCRFD + genderage
        "r224": np.asarray(im.resize((224, 224)), np.uint8),  # SE-ResNet-50 input (PIL default filter)
        "fn": np.asarray(im.resize((160, 160), Image.BILINEAR), np.uint8),  # torchvision Resize
    }
