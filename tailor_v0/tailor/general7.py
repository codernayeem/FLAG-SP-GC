"""Seventh general-vision face pass (`fgen7`, added 2026-11-03 for tailor_v11 step B, USER "Start B").
OpenCLIP ViT-bigG/14 trained on LAION-2B: the giant of `clip_vith14` (LAION-2B, fgen2, used by the FaRL members),
same image-text data source, ~2.5B parameters. Same recipe as metaclip2_g14 (fgen5):
  clip_bigg14   OpenCLIP ViT-bigG/14 LAION-2B 224, CLIP-projected image embedding (1280), L2
Preprocessing = timm pretrained_cfg mean/std at the native 224 (the loose image is 224 already), fp16, no crop, no TTA.
"""

from __future__ import annotations

import numpy as np

from tailor.encoders import DEVICE, TIMER, l2n

FGEN7 = {
    "clip_bigg14": ("vit_gigantic_patch14_clip_224.laion2b", "074c3d783ac850f5278e682bd85e1a0212e90753",
                    "LAION-2B English (web image-text pairs), OpenCLIP laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
                    "apache-2.0 (HF model card)"),
}
GEN7_OUTPUTS = tuple(FGEN7)


class FaceGeneral7GPU:
    BATCH = 32

    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.models, self.meta, self.cfg = {}, {}, {}
        for k, (name, rev, data, lic) in FGEN7.items():
            m = timm.create_model(name, pretrained=True, pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"})
            self.models[k] = m.half().to(DEVICE).eval()
            c = m.pretrained_cfg
            assert c["input_size"][1] == 224, c["input_size"]
            self.cfg[k] = (c["mean"], c["std"])
            self.meta[k] = {"checkpoint": f"hf:timm/{name}@{rev}", "training_data": data, "license": lic,
                            "preprocessing": f"loose image PIL resize 224x224 (r224), no crop; mean/std "
                            f"{c['mean']}/{c['std']}; fp16; timm head output (CLIP image projection), L2"}

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in GEN7_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            for k, m in self.models.items():
                mean, std = self.cfg[k]
                mu = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
                sd = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
                xn = ((x - mu) / sd).half()
                with torch.no_grad():
                    out[k].append(TIMER(k, lambda m=m, xn=xn: m(xn).float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
