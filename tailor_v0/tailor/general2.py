"""Second general-vision face pass (`fgen2`, added 2026-10-06 for tailor_v1).

CLIP ViT-L/14 image embeddings beat face-ID encoders for face-voice matching (tailor_v1 s7), so this pass adds
more image-text models on the same loose 224 image (`r224`):

  siglip2_so400m   google/siglip2-so400m-patch14-224, pooled (MAP head) image feature (1152), L2
  clip_vith14      laion/CLIP-ViT-H-14-laion2B-s32B-b79K, projected image embedding (1024), L2
  farl_b16         FaRL ViT-B/16 (CLIP trained on LAION-Face 20M), projected image embedding (512), L2;
                   OpenAI-format weights mapped onto transformers CLIPVisionModelWithProjection
                   (parity vs a direct OpenAI-layout forward: `farl_parity`)
"""

from __future__ import annotations

import os

import numpy as np

from tailor.encoders import DEVICE, TIMER, cache_dir, l2n

SIGLIP2 = ("google/siglip2-so400m-patch14-224", "78e403963a4f6a3640d07803284752326fdf4edf")
CLIP_H = ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c")
FARL_URL = "https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep64.pth"
FARL_SHA256 = "ab3534c4c2377a853926b99456fc4a10140ea092213b9c8d32458e06ec0961b7"
GEN2_OUTPUTS = ("siglip2_so400m", "clip_vith14", "farl_b16")
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
HALF = (0.5, 0.5, 0.5)


def farl_state_dict(path: str) -> dict:
    """OpenAI CLIP visual keys -> transformers CLIPVisionModelWithProjection keys."""
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    v = {k[len("visual."):]: t for k, t in sd.items() if k.startswith("visual.")}
    out = {
        "vision_model.embeddings.class_embedding": v["class_embedding"],
        "vision_model.embeddings.position_embedding.weight": v["positional_embedding"],
        "vision_model.embeddings.patch_embedding.weight": v["conv1.weight"],
        "vision_model.pre_layrnorm.weight": v["ln_pre.weight"], "vision_model.pre_layrnorm.bias": v["ln_pre.bias"],
        "vision_model.post_layernorm.weight": v["ln_post.weight"], "vision_model.post_layernorm.bias": v["ln_post.bias"],
        "visual_projection.weight": v["proj"].T.contiguous(),
    }
    n = 1 + max(int(k.split(".")[2]) for k in v if k.startswith("transformer.resblocks."))
    for i in range(n):
        s, d = f"transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."
        for a, b in (("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"), ("mlp.c_fc", "mlp.fc1"), ("mlp.c_proj", "mlp.fc2"),
                     ("attn.out_proj", "self_attn.out_proj")):
            out[d + b + ".weight"], out[d + b + ".bias"] = v[s + a + ".weight"], v[s + a + ".bias"]
        for name, w, bias in zip(("q", "k", "v"), v[s + "attn.in_proj_weight"].chunk(3), v[s + "attn.in_proj_bias"].chunk(3)):
            out[d + f"self_attn.{name}_proj.weight"], out[d + f"self_attn.{name}_proj.bias"] = w, bias
    return out


def load_farl(path: str):
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    cfg = CLIPVisionConfig(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
                           image_size=224, patch_size=16, projection_dim=512, hidden_act="quick_gelu")
    m = CLIPVisionModelWithProjection(cfg)
    sd = farl_state_dict(path)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"FaRL mapping: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return m


def farl_reference(path: str, x):
    """Direct forward in the OpenAI CLIP layout (float32), for the parity check only."""
    import torch
    import torch.nn.functional as F

    v = {k[len("visual."):]: t.float() for k, t in torch.load(path, map_location="cpu", weights_only=False)["state_dict"].items()
         if k.startswith("visual.")}
    h = F.conv2d(x, v["conv1.weight"], stride=16).flatten(2).transpose(1, 2)
    h = torch.cat([v["class_embedding"].expand(len(h), 1, -1), h], 1) + v["positional_embedding"]
    h = F.layer_norm(h, (768,), v["ln_pre.weight"], v["ln_pre.bias"])
    mha = torch.nn.MultiheadAttention(768, 12, batch_first=True)
    for i in range(12):
        s = f"transformer.resblocks.{i}."
        mha.load_state_dict({"in_proj_weight": v[s + "attn.in_proj_weight"], "in_proj_bias": v[s + "attn.in_proj_bias"],
                             "out_proj.weight": v[s + "attn.out_proj.weight"], "out_proj.bias": v[s + "attn.out_proj.bias"]})
        y = F.layer_norm(h, (768,), v[s + "ln_1.weight"], v[s + "ln_1.bias"])
        h = h + mha(y, y, y, need_weights=False)[0]
        y = F.layer_norm(h, (768,), v[s + "ln_2.weight"], v[s + "ln_2.bias"])
        y = F.linear(y, v[s + "mlp.c_fc.weight"], v[s + "mlp.c_fc.bias"])
        y = y * torch.sigmoid(1.702 * y)
        h = h + F.linear(y, v[s + "mlp.c_proj.weight"], v[s + "mlp.c_proj.bias"])
    h = F.layer_norm(h[:, 0], (768,), v["ln_post.weight"], v["ln_post.bias"])
    return h @ v["proj"]


def farl_parity(path: str, n: int = 4) -> float:
    """Min cosine between the mapped transformers model and the reference forward on random inputs."""
    import torch

    torch.manual_seed(0)
    x = torch.randn(n, 3, 224, 224)
    with torch.no_grad():
        a = load_farl(path).eval()(pixel_values=x).image_embeds
        b = farl_reference(path, x)
    return float(torch.nn.functional.cosine_similarity(a, b).min())


class FaceGeneral2GPU:
    BATCH = 64

    def __init__(self):
        import torch
        from transformers import AutoModel, CLIPVisionModelWithProjection

        self.torch = torch
        self.siglip = AutoModel.from_pretrained(SIGLIP2[0], revision=SIGLIP2[1], dtype=torch.float16).vision_model.to(DEVICE).eval()
        self.cliph = CLIPVisionModelWithProjection.from_pretrained(CLIP_H[0], revision=CLIP_H[1], dtype=torch.float16).to(DEVICE).eval()
        path = os.path.join(cache_dir(), os.path.basename(FARL_URL))
        self.farl = load_farl(path).half().to(DEVICE).eval()
        prep = "loose image PIL resize 224x224 (r224), no crop"
        self.meta = {
            "siglip2_so400m": {"checkpoint": f"hf:{SIGLIP2[0]}@{SIGLIP2[1]}", "training_data": "WebLI (Google, not released)",
                               "license": "apache-2.0 (model card)",
                               "preprocessing": f"{prep}; mean/std 0.5; fp16; vision pooler_output (MAP head, 1152), L2"},
            "clip_vith14": {"checkpoint": f"hf:{CLIP_H[0]}@{CLIP_H[1]}", "training_data": "LAION-2B English subset of LAION-5B",
                            "license": "mit", "preprocessing": f"{prep}; CLIP mean/std; fp16; image_embeds (1024), L2"},
            "farl_b16": {"checkpoint": f"{FARL_URL} sha256 {FARL_SHA256}", "training_data": "LAION-Face 20M (face image-text pairs from LAION-400M)",
                         "license": "MIT (github.com/FacePerceiver/FaRL)",
                         "preprocessing": f"{prep}; CLIP mean/std; fp16; OpenAI weights mapped to transformers CLIP; image_embeds (512), L2"},
        }

    def _norm(self, x, mean, std):
        torch = self.torch
        m = torch.tensor(mean, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        s = torch.tensor(std, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        return (x - m) / s

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in GEN2_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i : i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).half() / 255.0
            with torch.no_grad():
                xc = self._norm(x, CLIP_MEAN, CLIP_STD)
                out["siglip2_so400m"].append(TIMER("siglip2_so400m", lambda: self.siglip(pixel_values=self._norm(x, HALF, HALF)).pooler_output.float().cpu().numpy()))
                out["clip_vith14"].append(TIMER("clip_vith14", lambda: self.cliph(pixel_values=xc).image_embeds.float().cpu().numpy()))
                out["farl_b16"].append(TIMER("farl_b16", lambda: self.farl(pixel_values=xc).image_embeds.float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
