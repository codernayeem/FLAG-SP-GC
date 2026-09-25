import numpy as np
import pandas as pd

from flag.features import cache
from flag.features.voice_attr import CACHE_NAME, build


def test_voice_attr_oof_and_cache(tmp_path):
    rng = np.random.default_rng(0)
    rows, sha, emb = [], [], []
    for i in range(10):
        g = "m" if i % 2 else "f"
        centre = rng.normal(size=12) + (2.0 if g == "m" else -2.0)
        for k in range(5):
            s = f"v{i}_{k}"
            sha.append(s)
            emb.append(centre + 0.3 * rng.normal(size=12))
            rows.append({"identity": f"id{i}", "gender": g, "voice_sha1": s})
    for k in range(4):  # files outside training (dev/eval voices)
        sha.append(f"dev{k}")
        emb.append(rng.normal(size=12) + (2.0 if k % 2 else -2.0))
    idx = pd.DataFrame({"sha1": sha, "path": [f"p/{s}" for s in sha]})
    cache.write("synv", idx, np.array(emb, np.float32), {}, tmp_path)

    res = build("synv", pd.DataFrame(rows), tmp_path)
    assert res.oof_accuracy > 0.9 and res.n_train == 50
    index, p, meta = cache.read(CACHE_NAME, tmp_path)
    assert p.shape == (len(sha), 1) and meta["columns"] == ["p_male"]
    assert index.sha1.tolist() == sha
    p = p[:, 0]
    assert ((p >= 0) & (p <= 1)).all()
    assert p[-1] > 0.5 > p[-2]  # dev3 is male-like, dev2 female-like
    assert meta["source_encoder"] == "synv"
