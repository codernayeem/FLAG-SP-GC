"""Fifth general-vision face pass (`fgen5`, added 2026-10-31 for tailor_v10 step 4, USER "What next. Do it").
MetaCLIP 2 worldwide ViT-H/14 (fgen3) is in p027; this pass adds its giant sibling, trained on the same worldwide
(300+ languages) image-text data:
  metaclip2_g14   Meta MetaCLIP 2 worldwide ViT-bigG/14 224, CLIP-projected image embedding (1280), L2
Preprocessing = timm pretrained_cfg mean/std at the native 224 (the loose image is 224 already), fp16, no crop, no TTA.
"""

from __future__ import annotations

import numpy as np

from tailor.encoders import DEVICE, TIMER, l2n

FGEN5 = {
    "metaclip2_g14": ("vit_gigantic_patch14_clip_224.metaclip2_worldwide", "e85b88ebaea5d5a01632a0e11e69978de3b9a817",
                      "MetaCLIP 2 worldwide (web image-text pairs in 300+ languages)", "cc-by-nc-4.0 (HF model card)"),
}
GEN5_OUTPUTS = tuple(FGEN5)


class FaceGeneral5GPU:
    BATCH = 32

    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.models, self.meta, self.cfg = {}, {}, {}
        for k, (name, rev, data, lic) in FGEN5.items():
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
        out = {k: [] for k in GEN5_OUTPUTS}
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
