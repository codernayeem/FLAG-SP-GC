"""senet50 face encoder: architecture shape and preprocessing constants (no GPU, no weights)."""

import numpy as np
import pytest

pytest.importorskip("tailor")
torch = pytest.importorskip("torch")

from tailor import senet50  # noqa: E402


def test_preprocess_constants_and_bgr_order():
    assert senet50.BGR_MEANS.tolist() == pytest.approx([91.4953, 103.8827, 131.0912])
    rgb = np.zeros((1, 224, 224, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 10, 20, 30  # R, G, B
    out = senet50.preprocess(rgb)
    assert out.dtype == np.float32
    assert out[0, 0, 0].tolist() == pytest.approx([30 - 91.4953, 20 - 103.8827, 10 - 131.0912])


def test_architecture_shape_and_param_count():
    torch.manual_seed(0)
    m = senet50.SENet50().eval()
    with torch.no_grad():
        e = m(torch.randn(2, 3, 224, 224))
    assert tuple(e.shape) == (2, 2048)
    assert len(m.blocks) == 16
    n = sum(p.numel() for p in m.parameters())
    assert 26e6 < n < 29e6  # SE-ResNet-50 trunk without classifier


def test_l2_normalised_output_with_random_weights(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(senet50, "weights_path", lambda: "unused")
    monkeypatch.setattr(senet50, "load_weights", lambda m, p: m.eval())
    enc = senet50.SENet50Face(device="cpu")
    out = enc(np.random.default_rng(0).integers(0, 255, (2, 224, 224, 3), dtype=np.uint8))
    assert out.shape == (2, 2048) and out.dtype == np.float32
    assert np.linalg.norm(out, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert {"checkpoint", "training_data", "preprocessing"} <= set(enc.meta)
