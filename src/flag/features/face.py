"""Face detection, alignment, quality and encoders (runs on Kaggle GPU).

Images are loose 224x224 crops. We pad and upscale 2x before SCRFD detection (buffalo_l det_10g)
so small faces are found, pick the face with the best det_score x area x centrality, and align to
112x112 with the standard 5-point ArcFace template (insightface norm_crop). No detection: a centred
70% square crop resized to 112 (aligned=False).

All crops are kept in BGR uint8 (insightface convention); encoders convert as they need.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from flag.features.gpu import PROVIDERS, check_session, preload

PAD = 56
UPSCALE = 2.0
DET_SIZE = (640, 640)
FALLBACK_FRACTION = 0.7
INSIGHTFACE_RELEASE = "https://github.com/deepinsight/insightface/releases/download/v0.7/{}.zip"
ADAFACE_REPO = "minchul/cvlface_adaface_ir101_webface12m"
ADAFACE_REVISION = "54f602a0737bd1ee4a4e7e9fd089a485f397fefd"


def providers() -> list[str]:
    preload()
    return list(PROVIDERS)


def ensure_model_pack(name: str) -> Path:
    """Download an insightface model pack from the official GitHub release, flattening the
    nested folder some packs contain (the antelopev2 auto-download bug)."""
    root = Path(os.path.expanduser("~/.insightface/models"))
    dst = root / name
    if dst.exists() and list(dst.glob("*.onnx")):
        return dst
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / f"{name}.zip"
    urllib.request.urlretrieve(INSIGHTFACE_RELEASE.format(name), zpath)
    tmp = root / f"{name}_tmp"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(tmp)
    dst.mkdir(exist_ok=True)
    for onnx in tmp.rglob("*.onnx"):
        shutil.move(str(onnx), dst / onnx.name)
    shutil.rmtree(tmp)
    return dst


@dataclass
class Detection:
    aligned: np.ndarray  # 112x112x3 BGR
    ok: bool
    det_score: float
    bbox: np.ndarray  # in original image coordinates
    kps: np.ndarray | None  # 5x2, original coordinates


class Aligner:
    def __init__(self):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l", allowed_modules=["detection"], providers=providers()
        )
        self.app.prepare(ctx_id=0, det_size=DET_SIZE)
        check_session(self.app.det_model.session, "det_10g.onnx")

    def __call__(self, img_bgr: np.ndarray) -> Detection:
        from insightface.utils import face_align

        h, w = img_bgr.shape[:2]
        padded = cv2.copyMakeBorder(img_bgr, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
        big = cv2.resize(padded, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
        faces = self.app.det_model.detect(big, max_num=0, metric="default")
        bboxes, kpss = faces
        if bboxes is not None and len(bboxes):
            cx, cy = big.shape[1] / 2, big.shape[0] / 2
            best, best_val = 0, -1.0
            for i, b in enumerate(bboxes):
                area = (b[2] - b[0]) * (b[3] - b[1])
                dist = np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) / max(cx, cy)
                val = b[4] * area * max(0.0, 1.0 - dist)
                if val > best_val:
                    best, best_val = i, val
            kps_big = kpss[best]
            aligned = face_align.norm_crop(big, kps_big, image_size=112)
            to_orig = lambda p: p / UPSCALE - PAD  # noqa: E731
            return Detection(
                aligned,
                True,
                float(bboxes[best][4]),
                to_orig(bboxes[best][:4].reshape(2, 2)).ravel(),
                to_orig(kps_big),
            )
        side = int(min(h, w) * FALLBACK_FRACTION)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = cv2.resize(img_bgr[y0 : y0 + side, x0 : x0 + side], (112, 112))
        return Detection(crop, False, 0.0, np.array([x0, y0, x0 + side, y0 + side], float), None)


def quality(det: Detection) -> dict:
    gray = cv2.cvtColor(det.aligned, cv2.COLOR_BGR2GRAY)
    b = det.bbox
    yaw = np.nan
    if det.kps is not None:
        le, re, nose = det.kps[0], det.kps[1], det.kps[2]
        eye_dist = max(np.linalg.norm(re - le), 1e-6)
        yaw = float((nose[0] - (le[0] + re[0]) / 2) / eye_dist)
    return {
        "aligned": det.ok,
        "det_score": det.det_score,
        "box_size": float(np.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 0.0))),
        "blur_lapvar": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "yaw_proxy": yaw,
    }


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class InsightFaceRecognizer:
    """ArcFace ONNX from an insightface pack; flip TTA = mean of image and mirror, renormalised."""

    def __init__(self, pack: str, file_hint: str):
        from insightface.model_zoo import get_model

        d = ensure_model_pack(pack)
        cand = sorted(d.glob(f"*{file_hint}*.onnx"))
        if not cand:
            raise FileNotFoundError(
                f"{file_hint} not in {d}: {sorted(p.name for p in d.iterdir())}"
            )
        self.path = cand[0]
        self.model = get_model(str(self.path), providers=providers())
        self.model.prepare(ctx_id=0)
        check_session(self.model.session, self.path.name)

    def __call__(self, crops_bgr: np.ndarray) -> np.ndarray:
        a = self.model.get_feat(list(crops_bgr))
        b = self.model.get_feat(list(crops_bgr[:, :, ::-1]))
        return l2n(l2n(a) + l2n(b))


class AdaFaceRecognizer:
    """AdaFace IR-101 WebFace12M from the author's CVLFace Hugging Face repo (pinned revision).
    Input: RGB 112x112, normalised with mean 0.5, std 0.5."""

    def __init__(self, device: str = "cuda"):
        import sys

        import torch
        from huggingface_hub import snapshot_download
        from omegaconf import OmegaConf

        path = snapshot_download(ADAFACE_REPO, revision=ADAFACE_REVISION)
        cwd = os.getcwd()
        os.chdir(path)
        sys.path.insert(0, path)
        try:
            from models import get_model

            conf = OmegaConf.load("pretrained_model/model.yaml")
            model = get_model(conf)
            model.load_state_dict_from_path("pretrained_model/model.pt")
        finally:
            os.chdir(cwd)
            sys.path.remove(path)
        self.torch = torch
        self.device = device
        self.model = model.to(device).eval()

    def _embed(self, crops_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = crops_bgr[:, :, :, ::-1].astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - 0.5) / 0.5).transpose(0, 3, 1, 2).copy()).to(self.device)
        with torch.no_grad():
            out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.float().cpu().numpy()

    def __call__(self, crops_bgr: np.ndarray) -> np.ndarray:
        return l2n(l2n(self._embed(crops_bgr)) + l2n(self._embed(crops_bgr[:, :, ::-1])))


class GenderAge:
    """buffalo_l genderage head. Returns P(male) and age, as insightface computes them."""

    def __init__(self):
        from insightface.model_zoo import get_model

        d = ensure_model_pack("buffalo_l")
        self.model = get_model(str(d / "genderage.onnx"), providers=providers())
        self.model.prepare(ctx_id=0)
        check_session(self.model.session, "genderage.onnx")

    def __call__(self, img_bgr: np.ndarray, bbox: np.ndarray) -> tuple[float, float]:
        from insightface.utils import face_align

        m = self.model
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        center = ((bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2)
        scale = m.input_size[0] / (max(w, h) * 1.5)
        aimg, _ = face_align.transform(img_bgr, center, m.input_size[0], scale, 0)
        blob = cv2.dnn.blobFromImage(
            aimg,
            1.0 / m.input_std,
            tuple(aimg.shape[0:2][::-1]),
            (m.input_mean, m.input_mean, m.input_mean),
            swapRB=True,  # as in insightface 0.7.3 Attribute.get
        )
        pred = m.session.run(m.output_names, {m.input_name: blob})[0][0]
        logits = pred[:2] - pred[:2].max()
        p = np.exp(logits) / np.exp(logits).sum()
        return float(p[1]), float(pred[2] * 100)
