"""Sixth general-vision face pass (`fgen6`, added 2026-11-03 for tailor_v10 step 7, USER "Go" on plan item 2).
Google SigLIP 2 giant (WebLI, multilingual image-text, sigmoid loss): a different data source and loss from the
CLIP / MetaCLIP / PE-Core encoders in p027 and cand_fam12_pemg_s6.
  siglip2_g16   SigLIP 2 ViT-giant-opt/16 256, MAP-pooled image embedding (1536), L2
Preprocessing = timm pretrained_cfg mean/std; the loose 224 image is resized to the native 256 (bilinear, on the
GPU), fp16, no crop, no TTA.
"""

from __future__ import annotations

import numpy as np

from tailor.encoders import DEVICE, TIMER, l2n

FGEN6 = {
    "siglip2_g16": ("vit_giantopt_patch16_siglip_256.v2_webli", "f52e08e13d44e2bd84779ab3520fec29455b9a29",
                    "WebLI (multilingual web image-text pairs), SigLIP 2", "apache-2.0 (HF model card)"),
}
GEN6_OUTPUTS = tuple(FGEN6)


class FaceGeneral6GPU:
    BATCH = 32

    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.models, self.meta, self.cfg = {}, {}, {}
        for k, (name, rev, data, lic) in FGEN6.items():
            m = timm.create_model(name, pretrained=True, num_classes=0,
                                  pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"})
            self.models[k] = m.half().to(DEVICE).eval()
            c = m.pretrained_cfg
            size = int(c["input_size"][1])
            self.cfg[k] = (c["mean"], c["std"], size)
            self.meta[k] = {"checkpoint": f"hf:timm/{name}@{rev}", "training_data": data, "license": lic,
                            "preprocessing": f"loose image PIL resize 224x224 (r224), bilinear resize to {size} on GPU, "
                            f"no crop; mean/std {c['mean']}/{c['std']}; fp16; timm MAP-pooled image embedding, L2"}

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in GEN6_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            for k, m in self.models.items():
                mean, std, size = self.cfg[k]
                xs = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
                mu = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
                sd = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
                xn = ((xs - mu) / sd).half()
                with torch.no_grad():
                    out[k].append(TIMER(k, lambda m=m, xn=xn: m(xn).float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
