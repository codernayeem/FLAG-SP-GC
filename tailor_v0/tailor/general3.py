"""Third general-vision face pass (`fgen3`, added 2026-10-25 for tailor_v7 E6, USER GO).

tailor_v6 E4: image-text models carry the most voice-relevant face information beyond gender and age, so this pass
adds three newer image-text image towers (timm, weights pinned by HF revision) on the same loose 224 image (`r224`):

  pe_core_l14       Meta Perception Encoder PE-Core L/14 336, CLIP-projected image embedding (1024), L2
  dfn5b_vith14      Apple DFN5B-CLIP ViT-H/14 224, projected image embedding (1024), L2
  metaclip2_vith14  Meta MetaCLIP 2 worldwide ViT-H/14 224 (non-English web data), projected embedding (1024), L2

Preprocessing = each model's timm pretrained_cfg (mean/std; PE resizes 224 -> 336 bicubic), fp16, no crop, no TTA.
"""

from __future__ import annotations

import numpy as np

from tailor.encoders import DEVICE, TIMER, l2n

FGEN3 = {
    "pe_core_l14": ("vit_pe_core_large_patch14_336.fb", "e63206c8e3a0e9b699e40f31080eebd78fd2258e",
                    "Meta PE-Core training data (MetaCLIP-style 5.4B web image-text pairs + synthetic video captions)",
                    "apache-2.0 (HF model card)"),
    "dfn5b_vith14": ("vit_huge_patch14_clip_224.dfn5b", "f578dd8feffd415d1dd999618fe2fc55ed262d78",
                     "DFN-5B (5B filtered web image-text pairs, Apple)", "apple-amlr (HF card 'other'; verify before release)"),
    "metaclip2_vith14": ("vit_huge_patch14_clip_224.metaclip2_worldwide", "dda0415d5da9b312d21d9c244b7c5de375c17ea0",
                         "MetaCLIP 2 worldwide (web image-text pairs in 300+ languages)", "cc-by-nc-4.0 (HF model card)"),
}
GEN3_OUTPUTS = tuple(FGEN3)


class FaceGeneral3GPU:
    BATCH = 64

    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.models, self.meta, self.cfg = {}, {}, {}
        for k, (name, rev, data, lic) in FGEN3.items():
            m = timm.create_model(name, pretrained=True, pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"})
            self.models[k] = m.half().to(DEVICE).eval()
            c = m.pretrained_cfg
            self.cfg[k] = (c["input_size"][1], c["mean"], c["std"])
            self.meta[k] = {"checkpoint": f"hf:timm/{name}@{rev}", "training_data": data, "license": lic,
                            "preprocessing": f"loose image PIL resize 224x224 (r224), no crop; bicubic resize to "
                            f"{c['input_size'][1]}; mean/std {c['mean']}/{c['std']}; fp16; timm head output "
                            "(CLIP image projection), L2"}

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in GEN3_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            for k, m in self.models.items():
                size, mean, std = self.cfg[k]
                xs = x if size == 224 else torch.nn.functional.interpolate(x, size=(size, size), mode="bicubic",
                                                                           align_corners=False).clamp(0, 1)
                mu = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
                sd = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
                xn = ((xs - mu) / sd).half()
                with torch.no_grad():
                    out[k].append(TIMER(k, lambda m=m, xn=xn: m(xn).float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
