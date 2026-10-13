"""Checks on extracted caches.

    python -m tailor.verify parity            # challenge caches vs organiser / nym / fp32 references
    python -m tailor.verify coverage          # encoder x source table
    python -m tailor.verify sanity <source>   # same-modality identity EER per encoder

parity:
  vggface_fc7 vs organiser train/dev faces CSV (same file -> cosine should be ~1)
  ecapa_org   vs organiser train/dev voices CSV
  facenet     vs nym_data train_real facenet (same recipe except fp16 autocast in nym)
  ecapa_sb / wavlm_sv / arcface_r50 / arcface_r100 / adaface vs nym_data: different recipes
              (nym: full clip / unaligned crop), reported for information only
  wespeaker_r293 / r34 / wavlm_sv fp16 vs the fp32 SKT runtime on the same segments
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from flag.config import REPO_ROOT
from tailor import paths, sources


def _unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _cos(a, b):
    return np.sum(_unit(a) * _unit(b), axis=1)


def _load(source: str, enc: str):
    from flag.features import cache

    return cache.read(enc, paths.features(source))


def _stats(c: np.ndarray) -> dict:
    return {"n": int(len(c)), "min": float(np.min(c)), "p01": float(np.quantile(c, 0.01)),
            "median": float(np.median(c)), "mean": float(np.mean(c))}


def organiser_vectors(modality: str) -> pd.DataFrame:
    """sha1 -> organiser vector (train + dev CSVs; row i <-> list line i)."""
    from flag.data.provided import DIMS

    idx = sources.challenge_index()
    root = paths.raw() / "challenge" / "data"
    key = "faces" if modality == "face" else "voices"
    dim = DIMS[key]
    frames = []
    tr = idx[idx.split == "train"].sort_values("row_in_list")
    arr = pd.read_csv(next(root.rglob(f"train_set/features/{key}/train_English_{key}.csv")), header=None).to_numpy()[:, :dim]
    frames.append(pd.DataFrame({"sha1": tr[f"{modality}_sha1"].to_numpy(), "vec": list(arr.astype(np.float32))}))
    for (track, lang), g in idx[idx.split == "dev"].groupby(["track", "lang"]):
        g = g.sort_values("row_in_list")
        f = next(root.rglob(f"dev_set/{track}/features/{lang}_test_{key}.csv"))
        arr = pd.read_csv(f, header=None).to_numpy()[:, :dim]
        frames.append(pd.DataFrame({"sha1": g[f"{modality}_sha1"].to_numpy(), "vec": list(arr.astype(np.float32))}))
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("sha1")


def nym_vectors(rel: str) -> pd.DataFrame:
    # nym_data/ was deleted from the repo on 2026-10-05; the nym parity check needs it restored
    # from git history (commit 94b88be and earlier).
    """nym train_real parquet (index = pair_id) -> sha1 via the challenge index."""
    idx = sources.challenge_index()
    tr = idx[idx.split == "train"].set_index("pair_id")
    df = pd.read_parquet(REPO_ROOT / "nym_data" / rel)
    mod = "face" if rel.startswith("face") else "voice"
    sha = tr.loc[df.index, f"{mod}_sha1"].to_numpy()
    return pd.DataFrame({"sha1": sha, "vec": list(df.to_numpy(np.float32))}).drop_duplicates("sha1")


def compare(enc: str, ref: pd.DataFrame, source: str = "challenge") -> dict:
    index, emb, _ = _load(source, enc)
    m = index.reset_index().merge(ref, on="sha1")
    if not len(m):
        return {"n": 0}
    return _stats(_cos(emb[m["index"].to_numpy()], np.stack(m.vec)))


def fp16_check(n: int = 48) -> dict:
    """fp16 runtimes vs the fp32 SKT runtime on the same canonical segments."""
    import torch

    from flag.features.voice import WAVLM_SV, WeSpeakerOnnx
    from tailor.encoders import WavLM, WeSpeakerTorch
    from tailor.media import canonical_segments, fbank, load_audio_file

    man = sources.challenge()
    wavs = man[(man.modality == "voice")].ref.iloc[:: max(1, len(man) // n)].iloc[:n]
    segs = [s for p in wavs for s in canonical_segments(load_audio_file(p))[0]]
    fb = [fbank(s) for s in segs]
    out = {}
    for name in ("wespeaker_r293", "wespeaker_r34"):
        ref = WeSpeakerOnnx(name)
        r = np.concatenate([ref.sess.run(["embs"], {"feats": f[None]})[0] for f in fb])
        t = np.stack(WeSpeakerTorch(name)(fb))
        out[f"{name}_fp16_vs_onnx_fp32"] = _stats(_cos(r, t))
    from transformers import AutoFeatureExtractor, WavLMForXVector

    fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV)
    m32 = WavLMForXVector.from_pretrained(WAVLM_SV).cuda().eval()
    r = []
    with torch.no_grad():
        for s in segs:
            r.append(m32(**fe([s], sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings.float().cpu().numpy())
    t = np.stack(WavLM()(segs))
    out["wavlm_sv_fp16_vs_fp32"] = _stats(_cos(np.concatenate(r), t))
    out["segments"] = len(segs)
    return out


def parity() -> dict:
    rep: dict = {}
    rep["vggface_fc7_vs_organiser"] = compare("vggface_fc7", organiser_vectors("face"))
    rep["ecapa_org_vs_organiser"] = compare("ecapa_org", organiser_vectors("voice"))
    for enc, rel in [("facenet", "face/facenet/train_real_facenet_512d.parquet"),
                     ("arcface_r50", "face/arcface_buffalo/train_real_arcface_512d.parquet"),
                     ("arcface_r100", "face/arcface_r100/train_real_r100_512d.parquet"),
                     ("adaface_ir50", "face/adaface/train_real_adaface_512d.parquet"),
                     ("ecapa_sb", "voice/ecapa/train_real_ecapa_full.parquet"),
                     ("wavlm_sv", "voice/wavlm/train_real_wavlm_full.parquet")]:
        rep[f"{enc}_vs_nym"] = compare(enc, nym_vectors(rel))
    rep["fp16"] = fp16_check()
    return rep


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    from flag.metrics import eer as flag_eer

    return float(flag_eer(labels, scores))


def sanity(source: str, max_ids: int = 200, per_id: int = 10, seed: int = 0) -> dict:
    """Same-modality verification EER (identity labels from the item tables)."""
    rng = np.random.default_rng(seed)
    rep = {}
    root = paths.features(source)
    for enc_dir in sorted(p for p in root.iterdir() if p.is_dir() and (p / "emb.npy").exists()):
        enc = enc_dir.name
        if enc in ("face_attr", "face_quality"):
            continue
        index, emb, _ = _load(source, enc)
        if "identity" not in index or not index.identity.astype(bool).any():
            continue
        df = index[index.identity.astype(str) != ""].reset_index()
        ids = df.identity.unique()
        ids = rng.choice(ids, min(max_ids, len(ids)), replace=False)
        pick = df[df.identity.isin(ids)].groupby("identity").head(per_id)
        x = _unit(emb[pick["index"].to_numpy()])
        lab = pick.identity.to_numpy()
        s = x @ x.T
        iu = np.triu_indices(len(x), 1)
        rep[enc] = round(100 * eer((lab[iu[0]] == lab[iu[1]]).astype(int), s[iu]), 2)
    return rep


def coverage() -> pd.DataFrame:
    rows = []
    for src in sorted((paths.data_root() / "features").iterdir()):
        for enc in sorted(p for p in src.iterdir() if p.is_dir() and (p / "meta.json").exists()):
            m = json.loads((enc / "meta.json").read_text())
            rows.append({"source": src.name, "encoder": enc.name, "rows": m["rows"], "dim": m["dim"]})
    df = pd.DataFrame(rows)
    return df.pivot(index="encoder", columns="source", values="rows").fillna(0).astype(int) if len(df) else df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["parity", "coverage", "sanity"])
    ap.add_argument("source", nargs="?", default="challenge")
    a = ap.parse_args(argv)
    if a.what == "parity":
        rep = parity()
    elif a.what == "sanity":
        rep = {a.source: sanity(a.source)}
    else:
        tab = coverage()
        print(tab.to_string())
        tab.to_csv(paths.reports() / "coverage.csv")
        return 0
    print(json.dumps(rep, indent=1))
    out = paths.reports() / f"{a.what}_{a.source if a.what == 'sanity' else 'challenge'}.json"
    out.write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
