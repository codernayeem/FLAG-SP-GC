"""ECAPA2 speaker encoder (pass `vgen6`, added 2026-10-30 for tailor_v9, USER: "Try ECAPA2").

  ecapa2   Jenthe/ECAPA2 (Thienpondt & Demuynck, ASRU 2023; 27M params, 192-d), TorchScript with its own spectrogram
           front end, trained on VoxCeleb2 dev only (paper sec. 5; MUSAN/RIR augmentation). Vox1-O/E/H EER 0.34/0.52/0.99.

Weights from HF pinned by revision + sha256; CC-BY-NC-4.0, not gated. Nothing is trained or adapted by us.
The model is slow on the RTX 4070 (~18 segments/s fp32, ~29 with autocast fp16; the scripted STFT fails in .half()),
so every clip is embedded from AT MOST 2 segments: clips under 3 s whole (cropped to a multiple of 0.5 s, so few input
shapes), 3-6 s clips their first and last 3 s, longer clips the canonical 3 s windows at 1/4 and 3/4 of the window
list. clip = L2(mean of L2 segment embeddings); no windows are stored (the training heads use the clip embedding only,
win_p 0).
"""

from __future__ import annotations

import hashlib

import numpy as np

from flag.features.voice import SR, WIN_S
from tailor.encoders import DEVICE, TIMER, groups_by_len, l2n

REPO, REV = "Jenthe/ECAPA2", "207cb6d137c671a12ba820ebec3b719549b06c0f"
SHA256 = "9b12f6bfdb641297eb7a8c04993d0a62944586e4a1db52cc2ba86aec08980570"
VGEN6_OUTPUTS = ("ecapa2",)
SEG_BATCH = 16  # 3 s segments: 16 -> ~3.3 GB; 64 spills past the 12 GB card
WIN_LEN = int(WIN_S * SR)
HALF = SR // 2


def pick(segs: list[np.ndarray]) -> list[np.ndarray]:
    """At most 2 segments per clip (see module docstring)."""
    if len(segs) > 1:  # canonical 3 s windows of a clip over 6 s
        n = len(segs)
        return [segs[int(round(0.25 * (n - 1)))], segs[int(round(0.75 * (n - 1)))]]
    x = segs[0]
    if len(x) >= WIN_LEN:
        return [x[:WIN_LEN], x[-WIN_LEN:]]
    return [x[: max(HALF, len(x) // HALF * HALF)]]


class VoiceEcapa2GPU:
    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        p = hf_hub_download(REPO, "ecapa2.pt", revision=REV)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != SHA256:
            raise RuntimeError(f"{p}: sha256 {got} != pinned {SHA256}")
        self.model = torch.jit.load(p, map_location=DEVICE).eval()
        self.meta = {"ecapa2": {
            "checkpoint": f"hf:{REPO}@{REV}/ecapa2.pt sha256 {SHA256}",
            "training_data": "VoxCeleb2 dev (paper sec. 5), MUSAN + RIR augmentation",
            "license": "cc-by-nc-4.0 (HF model card tag)",
            "runtime": "TorchScript, autocast fp16 (STFT stays fp32)",
            "preprocessing": "canonical segments as wespeaker_r293, then at most 2 per clip (tailor.voice_ecapa2.pick); "
            "raw 16 kHz waveform into the model's own front end; clip = L2(mean of L2 segment embeddings)"}}

    def _embed(self, segs: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(segs)
        for part in groups_by_len([len(s) for s in segs], SEG_BATCH):
            x = torch.from_numpy(np.stack([segs[i] for i in part]).astype(np.float32)).to(DEVICE)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                e = self.model(x).float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out

    def __call__(self, items: list[dict]) -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
        segs, owner = [], []
        for bi, it in enumerate(items):
            s = pick(it["segs"])
            segs.extend(s)
            owner.extend([bi] * len(s))
        owner = np.asarray(owner)
        w = l2n(np.stack(TIMER("ecapa2", self._embed, segs)))
        wins = [w[owner == bi] for bi in range(len(items))]
        # no windows stored: finalize expects all canonical windows (n_win), and only <= 2 are embedded
        return {"ecapa2": (np.concatenate([l2n(x.mean(0)) for x in wins]), [])}
