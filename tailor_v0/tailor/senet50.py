"""VGGFace2 SE-ResNet-50 face encoder in PyTorch, rebuilt from the keras-vggface Keras weights.

Architecture and preprocessing follow keras_vggface (models.SENET50, utils.preprocess_input
version=2): RGB -> BGR, subtract (91.4953, 103.8827, 131.0912), no scaling, 224x224 input.
The embedding is the 2048-d global average pool (layer `avg_pool`), before the classifier.

Weights: https://github.com/rcmalli/keras-vggface/releases/download/v2.0/rcmalli_vggface_tf_senet50.h5
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_URL = (
    "https://github.com/rcmalli/keras-vggface/releases/download/v2.0/rcmalli_vggface_tf_senet50.h5"
)
WEIGHTS_FILE = "rcmalli_vggface_tf_senet50.h5"
BGR_MEANS = np.array([91.4953, 103.8827, 131.0912], dtype=np.float32)
BN_EPS = 1e-4
STAGES = [(2, 3, 64, 256, 1), (3, 4, 128, 512, 2), (4, 6, 256, 1024, 2), (5, 3, 512, 2048, 2)]


def preprocess(rgb_uint8: np.ndarray) -> np.ndarray:
    """(B, H, W, 3) RGB uint8 -> (B, H, W, 3) float32 BGR minus VGGFace2 means."""
    x = np.asarray(rgb_uint8, dtype=np.float32)[..., ::-1]
    return x - BGR_MEANS


class Block(nn.Module):
    """Bottleneck with squeeze-excitation; projection shortcut when `proj`."""

    def __init__(self, c_in, mid, c_out, stride, proj):
        super().__init__()
        bn = lambda c: nn.BatchNorm2d(c, eps=BN_EPS)  # noqa: E731
        self.reduce = nn.Conv2d(c_in, mid, 1, stride=stride, bias=False)
        self.reduce_bn = bn(mid)
        self.conv3 = nn.Conv2d(mid, mid, 3, padding=1, bias=False)
        self.conv3_bn = bn(mid)
        self.increase = nn.Conv2d(mid, c_out, 1, bias=False)
        self.increase_bn = bn(c_out)
        self.down = nn.Conv2d(c_out, c_out // 16, 1)
        self.up = nn.Conv2d(c_out // 16, c_out, 1)
        self.proj = nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False) if proj else None
        self.proj_bn = bn(c_out) if proj else None

    def forward(self, x):
        y = F.relu(self.reduce_bn(self.reduce(x)))
        y = F.relu(self.conv3_bn(self.conv3(y)))
        y = self.increase_bn(self.increase(y))
        s = torch.sigmoid(self.up(F.relu(self.down(y.mean((2, 3), keepdim=True)))))
        sc = self.proj_bn(self.proj(x)) if self.proj is not None else x
        return F.relu(y * s + sc)


class SENet50(nn.Module):
    """Trunk to the 2048-d average pool (no classifier)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, bias=False)  # Keras 'same' pad applied in forward
        self.conv1_bn = nn.BatchNorm2d(64, eps=BN_EPS)
        self.blocks = nn.ModuleDict()
        c_in = 64
        for stage, n, mid, c_out, stride in STAGES:
            for b in range(1, n + 1):
                self.blocks[f"{stage}_{b}"] = Block(
                    c_in, mid, c_out, stride if b == 1 else 1, proj=(b == 1)
                )
                c_in = c_out

    def forward(self, x):  # (B, 3, 224, 224) BGR mean-subtracted
        # Keras padding='same', stride 2, k=7 on 224: total 5 -> (2 before, 3 after)
        x = F.pad(x, (2, 3, 2, 3))
        x = F.relu(self.conv1_bn(self.conv1(x)))
        x = F.max_pool2d(x, 3, 2)  # Keras default 'valid'
        for blk in self.blocks.values():
            x = blk(x)
        return x.mean((2, 3))


def _hwio(k: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))


def load_weights(model: SENet50, h5_path: str) -> SENet50:
    import h5py

    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f

        def w(layer, kind):
            # weight names are like "<layer>/kernel:0"; group nesting is found via attrs
            g = root[layer]
            for wn in g.attrs["weight_names"]:
                wn = wn.decode() if isinstance(wn, bytes) else wn
                if wn.split("/")[-1] == f"{kind}:0":
                    return np.asarray(g[wn])
            raise KeyError(f"{layer}/{kind}")

        def setconv(mod, layer, bias=False):
            mod.weight.data = _hwio(w(layer, "kernel"))
            if bias:
                mod.bias.data = torch.from_numpy(w(layer, "bias").copy())

        def setbn(mod, layer):
            mod.weight.data = torch.from_numpy(w(layer, "gamma").copy())
            mod.bias.data = torch.from_numpy(w(layer, "beta").copy())
            mod.running_mean.data = torch.from_numpy(w(layer, "moving_mean").copy())
            mod.running_var.data = torch.from_numpy(w(layer, "moving_variance").copy())

        setconv(model.conv1, "conv1/7x7_s2")
        setbn(model.conv1_bn, "conv1/7x7_s2/bn")
        for key, blk in model.blocks.items():
            p = f"conv{key}"
            setconv(blk.reduce, f"{p}_1x1_reduce")
            setbn(blk.reduce_bn, f"{p}_1x1_reduce/bn")
            setconv(blk.conv3, f"{p}_3x3")
            setbn(blk.conv3_bn, f"{p}_3x3/bn")
            setconv(blk.increase, f"{p}_1x1_increase")
            setbn(blk.increase_bn, f"{p}_1x1_increase/bn")
            setconv(blk.down, f"{p}_1x1_down", bias=True)
            setconv(blk.up, f"{p}_1x1_up", bias=True)
            if blk.proj is not None:
                setconv(blk.proj, f"{p}_1x1_proj")
                setbn(blk.proj_bn, f"{p}_1x1_proj/bn")
    return model.eval()


def weights_path() -> str:
    from tailor.encoders import cache_dir

    p = os.path.join(cache_dir(), WEIGHTS_FILE)
    if not os.path.exists(p):
        tmp = p + ".part"
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        os.replace(tmp, p)
    return p


class SENet50Face:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = load_weights(SENet50(), weights_path()).to(device).eval()
        self.meta = {
            "checkpoint": WEIGHTS_URL,
            "training_data": "VGGFace2 (SE-ResNet-50, fine-tuned from MS1M per VGGFace2 paper)",
            "preprocessing": (
                "224x224 RGB crop (PIL resize), RGB->BGR, subtract (91.4953, 103.8827, 131.0912), "
                "no scaling; 2048-d global average pool, L2-normalised"
            ),
        }

    @torch.no_grad()
    def __call__(self, rgb224_uint8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(preprocess(rgb224_uint8).transpose(0, 3, 1, 2).copy()).to(self.device)
        e = self.model(x).float()
        return F.normalize(e, dim=1).cpu().numpy().astype(np.float32)
