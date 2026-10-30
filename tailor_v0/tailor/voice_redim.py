"""ReDimNet speaker encoder (pass `vgen4`, added 2026-10-25 for tailor_v7 E6, USER GO).

  redimnet_m   IDRnD ReDimNet M, pretrained on VoxBlink2 and fine-tuned on VoxBlink2 + VoxCeleb2 + CN-Celeb
               (`ft_mix`), 192-d. tailor_v6 E4: many-speaker speaker-ID encoders carry the most voice information
               beyond gender and age; this one adds CN-Celeb speakers and a different architecture family.

Code from github.com/IDRnD/ReDimNet pinned at a commit (torch.hub), weights from its GitHub release pinned by
sha256 (MIT). Input = raw 16 kHz waveform of the same canonical segments as wespeaker_r293 / vb2_samr100
(VAD, <= 6 s whole, else 3 s / 1.5 s windows); the model computes its own mel front end. Mixed precision
(autocast fp16; min cosine to fp32 0.99999 on a test batch). clip = L2(mean of L2 segment embeddings), windows kept.
The FAQ (2026-10-25) allows publicly available encoders pretrained on VoxBlink2 / VoxCeleb / CN-Celeb; nothing
here is trained or adapted by us.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from tailor.encoders import DEVICE, TIMER, groups_by_len, l2n

REPO = "IDRnD/ReDimNet:ce039a624cb99fe127702ceb94c6080090e5032f"
CKPT = ("M-vb2+vox2+cnc-ft_mix.pt", "1e0716c2f351e79df054554f17c525b899045d2d05e4c839208b975e87d94e6a")
VGEN4_OUTPUTS = ("redimnet_m",)
SEG_BATCH = 128  # 3 s windows: 14.5 -> 5.7 ms/segment at 128 (fp16 autocast)


class VoiceRedimGPU:
    def __init__(self):
        import torch

        self.torch = torch
        m = torch.hub.load(REPO, "ReDimNet", model_name="M", train_type="ft_mix", dataset="vb2+vox2+cnc",
                           trust_repo=True)
        p = os.path.join(torch.hub.get_dir(), "checkpoints", CKPT[0])
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != CKPT[1]:
            raise RuntimeError(f"{p}: sha256 {got} != pinned {CKPT[1]}")
        self.model = m.to(DEVICE).eval()
        self.meta = {"redimnet_m": {
            "checkpoint": f"github.com/{REPO.replace(':', '@')} release latest/{CKPT[0]} sha256 {CKPT[1]}",
            "training_data": "VoxBlink2 (pretraining), fine-tuned on VoxBlink2 + VoxCeleb2 + CN-Celeb",
            "license": "MIT",
            "runtime": "torch, autocast fp16",
            "preprocessing": "canonical segments as wespeaker_r293 (raw waveform into the model's own mel front end); "
            "clip = L2(mean of L2 segment embeddings)"}}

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
            segs.extend(it["segs"])
            owner.extend([bi] * len(it["segs"]))
        owner = np.asarray(owner)
        w = l2n(np.stack(TIMER("redimnet_m", self._embed, segs)))
        wins = [w[owner == bi] for bi in range(len(items))]
        return {"redimnet_m": (np.concatenate([l2n(x.mean(0)) for x in wins]), wins)}
