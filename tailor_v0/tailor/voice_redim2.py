"""ReDimNet2 speaker encoder (pass `vgen5`, added 2026-10-27 for tailor_v7 E7 stage 3, USER GO).

  redimnet2_b6   PalabraAI ReDimNet2 B6 (12.3M params), trained on VoxBlink2 + VoxCeleb2 (`vb2+vox2_v0`) with
                 large-margin fine-tuning (`lm`). Vox1-H EER 0.67 vs about 1.3 for ReDimNet v1 M (redimnet_m).

Code from github.com/PalabraAI/redimnet2 pinned at a commit (torch.hub), weights from its GitHub release v1.0.0
pinned by sha256 (= the digest GitHub lists for the asset; MIT). Same input and pooling as redimnet_m
(tailor.voice_redim): raw 16 kHz waveform of the canonical segments, the model's own mel front end, autocast fp16,
clip = L2(mean of L2 segment embeddings), windows kept. The FAQ (2026-10-25) allows publicly available encoders
pretrained on VoxBlink2 / VoxCeleb; nothing here is trained or adapted by us.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from flag.features.voice import SR, WIN_S
from tailor.encoders import DEVICE, TIMER, groups_by_len, l2n

REPO = "PalabraAI/redimnet2:c5bbe0b76e37df698c403f8844e41304ceab6307"
CKPT = ("b6-vb2+vox2_v0-lm.pt", "e0a7d340a92f798720d1208949aa6a6bd0cddcb0ba7d4cec33596a17a484e6a2")
VGEN5_OUTPUTS = ("redimnet2_b6",)
SEG_BATCH = 16  # 2026-10-27 test: 7.8 ms/3 s segment, 2.0 GB; 64+ spills past the 12 GB card (37-48 ms)
# cuDNN plans every new input shape on the host (~4-5 s for B6), and whole clips (<= 6 s) almost all have their own
# length. So only the fixed-length windows go through cuDNN (fp16); any other length runs without cuDNN in fp32
# (47 ms, cosine 1.000000 to cuDNN fp32; cuDNN fp16 0.999997). First pilot without this: 1 item/s instead of ~20.
WIN_LEN = int(WIN_S * SR)


class VoiceRedim2GPU:
    def __init__(self):
        import torch

        self.torch = torch
        p = os.path.join(torch.hub.get_dir(), "checkpoints", CKPT[0])
        if os.path.exists(p):  # check before torch.hub unpickles it (weights_only=False)
            got = hashlib.sha256(open(p, "rb").read()).hexdigest()
            if got != CKPT[1]:
                raise RuntimeError(f"{p}: sha256 {got} != pinned {CKPT[1]}")
        m = torch.hub.load(REPO, "redimnet2", model_name="b6", train_type="lm", dataset="vb2+vox2_v0",
                           pretrained=True, trust_repo=True)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != CKPT[1]:
            raise RuntimeError(f"{p}: sha256 {got} != pinned {CKPT[1]}")
        self.model = m.to(DEVICE).eval()
        self.meta = {"redimnet2_b6": {
            "checkpoint": f"github.com/{REPO.replace(':', '@')} release v1.0.0/{CKPT[0]} sha256 {CKPT[1]}",
            "training_data": "VoxBlink2 + VoxCeleb2 (vb2+vox2_v0), large-margin fine-tuning",
            "license": "MIT",
            "runtime": "torch; 3 s windows cuDNN + autocast fp16, other lengths fp32 without cuDNN",
            "preprocessing": "canonical segments as wespeaker_r293 (raw waveform into the model's own mel front end); "
            "clip = L2(mean of L2 segment embeddings)"}}

    def _embed(self, segs: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(segs)
        for part in groups_by_len([len(s) for s in segs], SEG_BATCH):
            x = torch.from_numpy(np.stack([segs[i] for i in part]).astype(np.float32)).to(DEVICE)
            fixed = x.shape[1] == WIN_LEN
            with torch.no_grad(), torch.backends.cudnn.flags(enabled=fixed), \
                    torch.autocast("cuda", dtype=torch.float16, enabled=fixed):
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
        w = l2n(np.stack(TIMER("redimnet2_b6", self._embed, segs)))
        wins = [w[owner == bi] for bi in range(len(items))]
        return {"redimnet2_b6": (np.concatenate([l2n(x.mean(0)) for x in wins]), wins)}
