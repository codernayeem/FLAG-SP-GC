"""VGG-Face (VGG-16, Parkhi et al. 2015) in PyTorch, loaded from the Keras weights the organisers use.

The organisers' extractor (competition resource/FLAG_2027/feature_extraction/extract_face_features.py)
builds the deepface-style Keras VGG-Face and loads `vgg_face_weights.h5`; their fc7 output is the
ReLU after the 1x1 "fc7" convolution. We rebuild the same network in torch so we can (a) extract
identical fc7 features for new faces (external identities) and (b) fine-tune fc6/fc7 from cached
pool5 activations. Preprocessing is copied from the organiser code: resize 224, RGB -> BGR, subtract
the VGG-Face channel means, no scaling.

Weights: https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.h5
(the file name the organiser code expects; parity with the provided features is checked by
flag.jobs.vggface before any use).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_URL = (
    "https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.h5"
)
BGR_MEANS = np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)
CONV_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


def load_image(path) -> np.ndarray:
    """(224, 224, 3) float32 BGR minus channel means, exactly as the organiser load_img."""
    from PIL import Image

    im = Image.open(path).convert("RGB").resize((224, 224))
    arr = np.asarray(im, dtype=np.float32)[..., ::-1].copy()
    return arr - BGR_MEANS


class VGGFaceTrunk(nn.Module):
    """Conv layers up to pool5 (output 512 x 7 x 7)."""

    def __init__(self):
        super().__init__()
        layers, c_in = [], 3
        for v in CONV_CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c_in, v, 3, padding=1), nn.ReLU(inplace=True)]
                c_in = v
        self.features = nn.Sequential(*layers)

    def forward(self, x):  # x: (B, 3, 224, 224) BGR mean-subtracted
        return self.features(x)


class VGGFaceTop(nn.Module):
    """fc6 (7x7 conv == linear on flattened pool5) and fc7, each followed by ReLU.

    `pool5` input is (B, 512, 7, 7) or flattened in (C, H, W) order.
    """

    def __init__(self):
        super().__init__()
        self.fc6 = nn.Linear(512 * 7 * 7, 4096)
        self.fc7 = nn.Linear(4096, 4096)

    def forward(self, pool5, dropout: float = 0.0):
        x = pool5.flatten(1)
        x = F.relu(self.fc6(x))
        if dropout:
            x = F.dropout(x, dropout, self.training)
        return F.relu(self.fc7(x))


def _keras_kernels(h5_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(kernel, bias) of every weighted layer, in model order."""
    import h5py

    out = []
    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        names = [n.decode() if isinstance(n, bytes) else n for n in root.attrs["layer_names"]]
        for name in names:
            g = root[name]
            wnames = [w.decode() if isinstance(w, bytes) else w for w in g.attrs["weight_names"]]
            if not wnames:
                continue
            k = np.asarray(g[wnames[0]])
            b = np.asarray(g[wnames[1]])
            out.append((k, b))
    return out


def load_vggface(h5_path: str) -> tuple[VGGFaceTrunk, VGGFaceTop]:
    """Build trunk + top and copy the Keras weights (13 convs, fc6, fc7; fc8 unused)."""
    kernels = _keras_kernels(h5_path)
    if len(kernels) != 16:
        raise ValueError(f"expected 16 weighted layers in {h5_path}, found {len(kernels)}")
    trunk, top = VGGFaceTrunk(), VGGFaceTop()
    convs = [m for m in trunk.features if isinstance(m, nn.Conv2d)]
    for conv, (k, b) in zip(convs, kernels[:13], strict=True):
        conv.weight.data = torch.from_numpy(k.transpose(3, 2, 0, 1).copy())  # HWIO -> OIHW
        conv.bias.data = torch.from_numpy(b.copy())
    k6, b6 = kernels[13]  # (7, 7, 512, 4096) conv == linear over (H, W, C)
    # Keras flattens NHWC; torch pool5 flattens (C, H, W): reorder to (out, C, H, W)
    top.fc6.weight.data = torch.from_numpy(k6.transpose(3, 2, 0, 1).reshape(4096, -1).copy())
    top.fc6.bias.data = torch.from_numpy(b6.copy())
    k7, b7 = kernels[14]  # (1, 1, 4096, 4096)
    top.fc7.weight.data = torch.from_numpy(k7[0, 0].T.copy())
    top.fc7.bias.data = torch.from_numpy(b7.copy())
    return trunk.eval(), top.eval()


@torch.no_grad()
def extract(trunk, top, images_bgr: np.ndarray, device: str = "cuda"):
    """(pool5 float16 (B, 25088), fc7 float32 (B, 4096)) for a batch of load_image arrays."""
    x = torch.from_numpy(images_bgr.transpose(0, 3, 1, 2).copy()).to(device)
    p5 = trunk(x)
    fc7 = top(p5)
    return p5.flatten(1).half().cpu().numpy(), fc7.float().cpu().numpy()
