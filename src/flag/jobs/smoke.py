"""Kaggle smoke job: record library versions, check the GPU, run one face and one voice
through one encoder each. Writes $FLAG_OUT/smoke.json."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import traceback

import numpy as np

PACKAGES = [
    "torch",
    "torchaudio",
    "numpy",
    "pandas",
    "pyarrow",
    "sklearn",
    "scipy",
    "cv2",
    "onnxruntime",
    "insightface",
    "speechbrain",
    "soundfile",
    "librosa",
    "silero_vad",
    "huggingface_hub",
    "transformers",
]


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
            out[p] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001 - we record every failure
            out[p] = f"IMPORT FAILED: {type(e).__name__}: {e}"
    import torch

    out["cuda"] = torch.version.cuda
    out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    try:
        import onnxruntime as ort

        out["ort_providers"] = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        pass
    return out


def face_probe() -> dict:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    img = (np.random.default_rng(0).random((224, 224, 3)) * 255).astype(np.uint8)
    faces = app.get(img)
    return {"buffalo_l_models": sorted(app.models), "faces_on_noise": len(faces)}


def voice_probe() -> dict:
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="/kaggle/working/sb_ecapa",
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )
    wav = torch.randn(1, 16000 * 3)
    emb = enc.encode_batch(wav)
    return {"ecapa_shape": list(emb.shape)}


def main() -> int:
    out_dir = os.environ.get("FLAG_OUT", ".")
    report: dict = {"versions": versions()}
    for name, fn in (("face", face_probe), ("voice", voice_probe)):
        try:
            report[name] = fn()
        except Exception:  # noqa: BLE001
            report[name] = {"error": traceback.format_exc(limit=5)}
    report["pip_freeze"] = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout.splitlines()
    with open(os.path.join(out_dir, "smoke.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "pip_freeze"}, indent=1))
    ok = "error" not in report["face"] and "error" not in report["voice"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
