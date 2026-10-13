"""General-purpose vision encoders on the loose 224 crop (pass `fgen`, added 2026-10-06 for tailor_v1).

Face-ID encoders are trained to ignore appearance cues (age, build, hair, ethnicity) that predict a voice;
general vision models keep them. Input is the same 224x224 loose image SE-ResNet-50 uses (`r224`).

  clip_vitl14    openai/clip-vit-large-patch14 vision tower, projected image embedding (768), L2
  dinov2_vitl14  facebook/dinov2-large, CLS token of the last layer (1024), L2
  vggface_fc7    VGG-Face fc7 after ReLU (4096), organiser recipe (r224 = PIL default resize, RGB->BGR minus
                 VGG means); not normalised, as the organiser features (re-added 2026-10-06 for tailor_v1)
"""

from __future__ import annotations

import numpy as np

import os

from tailor.encoders import DEVICE, TIMER, cache_dir, l2n

CLIP = ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41")
DINO = ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c")
GEN_OUTPUTS = ("clip_vitl14", "dinov2_vitl14", "vggface_fc7")
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class FaceGeneralGPU:
    BATCH = 128

    def __init__(self):
        import torch
        from transformers import AutoModel, CLIPVisionModelWithProjection

        self.torch = torch
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP[0], revision=CLIP[1], dtype=torch.float16).to(DEVICE).eval()
        self.dino = AutoModel.from_pretrained(DINO[0], revision=DINO[1], dtype=torch.float16).to(DEVICE).eval()
        from flag.features.vggface import BGR_MEANS, WEIGHTS_URL, load_vggface

        trunk, top = load_vggface(os.path.join(cache_dir(), "vgg_face_weights.h5"))
        self.vgg = torch.nn.Sequential(trunk, top).to(DEVICE).eval()
        self.bgr_means = BGR_MEANS
        prep = "loose image PIL resize 224x224 (r224), no crop"
        self.meta = {
            "clip_vitl14": {"checkpoint": f"hf:{CLIP[0]}@{CLIP[1]}", "training_data": "OpenAI WIT-400M image-text pairs",
                            "license": "MIT (github.com/openai/CLIP)",
                            "preprocessing": f"{prep}; CLIP mean/std; fp16; image_embeds (768), L2"},
            "dinov2_vitl14": {"checkpoint": f"hf:{DINO[0]}@{DINO[1]}", "training_data": "LVD-142M (self-supervised)",
                              "license": "apache-2.0", "preprocessing": f"{prep}; ImageNet mean/std; fp16; CLS (1024), L2"},
            "vggface_fc7": {"checkpoint": WEIGHTS_URL, "training_data": "VGG Face dataset",
                            "preprocessing": "organiser load_img: PIL RGB resize 224 (PIL default filter), RGB->BGR, minus VGG-Face means; fc7 after ReLU; fp32 compute, stored fp16"},
        }

    def _norm(self, x, mean, std):
        torch = self.torch
        m = torch.tensor(mean, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        s = torch.tensor(std, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        return (x - m) / s

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        clip, dino, vgg = [], [], []
        bgr = r224[..., ::-1].astype(np.float32) - self.bgr_means
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).half() / 255.0
            with torch.no_grad():
                clip.append(TIMER("clip_vitl14", lambda: self.clip(pixel_values=self._norm(x, CLIP_MEAN, CLIP_STD)).image_embeds.float().cpu().numpy()))
                dino.append(TIMER("dinov2_vitl14", lambda: self.dino(pixel_values=self._norm(x, IMNET_MEAN, IMNET_STD)).last_hidden_state[:, 0].float().cpu().numpy()))
                xb = torch.from_numpy(bgr[i : i + self.BATCH].transpose(0, 3, 1, 2).copy()).to(DEVICE)
                vgg.append(TIMER("vggface_fc7", lambda: self.vgg(xb).float().cpu().numpy()))
        return {"clip_vitl14": l2n(np.concatenate(clip)).astype(np.float16), "dinov2_vitl14": l2n(np.concatenate(dino)).astype(np.float16),
                "vggface_fc7": np.concatenate(vgg).astype(np.float16)}
