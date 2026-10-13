"""VoxBlink2-pretrained WeSpeaker speaker encoders (pass `vgen3`, added 2026-10-11 for tailor_v5, USER GO).

  vb2_samr100     SimAM-ResNet100 trained on VoxBlink2 (multilingual, 100k+ speakers)
  vb2_samr100ft   the same pretrained on VoxBlink2, fine-tuned on VoxCeleb2

Official WeSpeaker runtime models (docs/pretrained.md), fetched from the WeSpeaker hub on ModelScope
(dataset wenet/wespeaker_pretrained_models, the source the wespeaker CLI itself uses; the wenet.org.cn
links of the docs had an expired TLS certificate). Pinned by sha256 below. Recipe = wespeaker_r293:
the same canonical segments (VAD, <= 6 s whole, else 3 s / 1.5 s windows) and the same 80-d kaldi fbank,
ONNX graph converted with onnx2torch, fp16; clip = L2(mean of L2 segment embeddings), windows kept.
The organisers allow audio encoders pretrained on VoxBlink2 (FAQ email 2026-10-05); nothing here is
trained or adapted by us.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from tailor import paths
from tailor.encoders import DEVICE, TIMER, groups_by_len, l2n

VB2_MODELS = {
    "vb2_samr100": ("voxblink2_samresnet100.onnx", "c4dc252ec3a06c6428d206284a397673b970ffa69f58a78ac828290cd07f7088"),
    "vb2_samr100ft": ("voxblink2_samresnet100_ft.onnx",
                      "c745571610ae105494a122e0597e5806e3f2e5de5a77e9ba91c915572e41861a"),
}
VGEN3_OUTPUTS = tuple(VB2_MODELS)
HUB = "modelscope dataset wenet/wespeaker_pretrained_models (https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree)"


def model_path(fname: str) -> Path:
    return paths.data_root() / "models" / "wespeaker_vb2" / fname


def _fix_clip(m):
    """onnx2torch reads an absent optional Clip bound (input name '') as a dynamic tensor and refuses it:
    drop trailing empty inputs, and give an empty min that precedes a max a constant -inf (same arithmetic)."""
    import onnx
    from onnx import helper

    for i, node in enumerate(m.graph.node):
        if node.op_type != "Clip":
            continue
        ins = list(node.input)
        while ins and ins[-1] == "":
            ins.pop()
        if len(ins) == 3 and ins[1] == "":
            ins[1] = f"_clip_min_{i}"
            m.graph.initializer.append(helper.make_tensor(ins[1], onnx.TensorProto.FLOAT, [], [float("-inf")]))
        del node.input[:]
        node.input.extend(ins)
    return m


class VoiceVB2GPU:
    def __init__(self):
        import onnx
        import torch
        from onnx2torch import convert

        self.torch = torch
        self.models, self.meta = {}, {}
        for name, (fname, sha) in VB2_MODELS.items():
            p = model_path(fname)
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != sha:
                raise RuntimeError(f"{p}: sha256 {got} != pinned {sha}")
            self.models[name] = convert(_fix_clip(onnx.load(p))).eval().to(DEVICE).half()
            self.meta[name] = {
                "checkpoint": f"{HUB}/{fname} sha256 {sha}",
                "training_data": "VoxBlink2 (multilingual YouTube, 100k+ speakers)"
                + ("; fine-tuned on VoxCeleb2 dev" if name.endswith("ft") else ""),
                "runtime": "onnx2torch conversion of the ONNX graph, fp16",
                "preprocessing": "as wespeaker_r293: canonical segments + 80-d kaldi fbank; "
                "clip = L2(mean of L2 segment embeddings)",
            }

    def _embed(self, model, fbanks: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(fbanks)
        for part in groups_by_len([len(f) for f in fbanks]):
            x = torch.from_numpy(np.stack([fbanks[i] for i in part])).to(DEVICE).half()
            with torch.no_grad():
                e = model(x).float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out

    def __call__(self, items: list[dict]) -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
        fb, owner = [], []
        for bi, it in enumerate(items):
            fb.extend(it["fbank"])
            owner.extend([bi] * len(it["fbank"]))
        owner = np.asarray(owner)
        out = {}
        for name, m in self.models.items():
            w = l2n(np.stack(TIMER(name, self._embed, m, fb)))
            wins = [w[owner == bi] for bi in range(len(items))]
            out[name] = (np.concatenate([l2n(x.mean(0)) for x in wins]), wins)
        return out
