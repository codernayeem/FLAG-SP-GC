"""ONNX Runtime GPU helpers.

onnxruntime-gpu must match the image's CUDA major version (Kaggle: CUDA 12.x -> ORT 1.21-1.26).
A mismatch does not raise: ORT logs an error and silently runs on CPU. `check_session` turns that
into a hard failure whenever a GPU is present.
"""

from __future__ import annotations

import os

PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
_PRELOADED = False


def preload() -> None:
    """Load CUDA/cuDNN from the torch wheels before ORT looks for them."""
    global _PRELOADED
    if _PRELOADED:
        return
    import importlib

    importlib.import_module("torch")  # torch first: it loads the CUDA/cuDNN libraries ORT needs
    ort = importlib.import_module("onnxruntime")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    _PRELOADED = True


def gpu_expected() -> bool:
    if os.environ.get("FLAG_ALLOW_CPU_ONNX") == "1":
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def check_session(session, name: str) -> None:
    used = session.get_providers()
    if gpu_expected() and "CUDAExecutionProvider" not in used:
        raise RuntimeError(
            f"{name}: ONNX Runtime is on {used} although a GPU is present; "
            "check the onnxruntime-gpu / CUDA version match"
        )
