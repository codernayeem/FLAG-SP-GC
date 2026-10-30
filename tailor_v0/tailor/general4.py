"""Fourth general-vision face pass (`fgen4`, added 2026-10-29 for tailor_v8, USER GO "continue on full force").

PE-Core L (fgen3) was the best face encoder of tailor_v7 E6 and is in p025; this pass adds its large sibling:

  pe_core_g14   Meta Perception Encoder PE-Core G/14 (native 448), CLIP-projected image embedding (1280), L2

Run at 336 px, not 448: on 1,644 FLAG train faces (70 ids) the face-face EER was 11.19 at 336, 13.17 at 448, 13.04 at
224 (PE-Core L 336: 12.14); our crops are 224 px, so 448 only upsamples further (tailor_v8/NOTES.md).
Preprocessing = timm pretrained_cfg mean/std, bicubic resize 224 -> 336, dynamic_img_size (position embeddings
interpolated), fp16, no crop, no TTA.
"""

from __future__ import annotations

import numpy as np

from tailor.encoders import DEVICE, TIMER, l2n

SIZE = 336
FGEN4 = {
    "pe_core_g14": ("vit_pe_core_gigantic_patch14_448.fb", "fb096c09d13bd2e3827aed4dbdffb8a6b8e0c10b",
                    "Meta PE-Core training data (MetaCLIP-style 5.4B web image-text pairs + synthetic video captions)",
                    "apache-2.0 (HF model card)"),
}
GEN4_OUTPUTS = tuple(FGEN4)


class FaceGeneral4GPU:
    BATCH = 32

    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.models, self.meta, self.cfg = {}, {}, {}
        for k, (name, rev, data, lic) in FGEN4.items():
            m = timm.create_model(name, pretrained=True, dynamic_img_size=True,
                                  pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"})
            self.models[k] = m.half().to(DEVICE).eval()
            c = m.pretrained_cfg
            self.cfg[k] = (c["mean"], c["std"])
            self.meta[k] = {"checkpoint": f"hf:timm/{name}@{rev}", "training_data": data, "license": lic,
                            "preprocessing": f"loose image PIL resize 224x224 (r224), no crop; bicubic resize to {SIZE} "
                            f"(native {c['input_size'][1]}, dynamic_img_size); mean/std {c['mean']}/{c['std']}; fp16; "
                            "timm head output (CLIP image projection), L2"}

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in GEN4_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            xs = torch.nn.functional.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
            for k, m in self.models.items():
                mean, std = self.cfg[k]
                mu = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
                sd = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
                xn = ((xs - mu) / sd).half()
                with torch.no_grad():
                    out[k].append(TIMER(k, lambda m=m, xn=xn: m(xn).float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
