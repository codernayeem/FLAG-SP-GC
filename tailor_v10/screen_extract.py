"""tailor_v10 step 4: candidate face encoders on the screening subset (plan: tailor_v10/NOTES.md step 4).

Faces = training-identity subset + the CV faces of the flag/MAV cells; never dev or eval faces. Inputs are decoded once
with the extraction worker (tailor.extract.load_item, the cache recipe: loose image -> r224) and kept in
tailor_data/work/screen/r224.npy; each candidate then writes tailor_data/work/screen/<enc>/{index.parquet, emb.npy,
meta.json}. Index rows = (source, sha1) in subset order.

TV_ROOT=tailor_v7/x8 python tailor_v10/screen_extract.py [enc ...]
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from errors import P027  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_data" / "work" / "screen"
CANDS = {
    "metaclip2_g14": ("vit_gigantic_patch14_clip_224.metaclip2_worldwide", "e85b88ebaea5d5a01632a0e11e69978de3b9a817", None),
    "clip_bigg14": ("vit_gigantic_patch14_clip_224.laion2b", "074c3d783ac850f5278e682bd85e1a0212e90753", None),
    "pe_lang_g14": ("vit_pe_lang_gigantic_patch14_448.fb", "e08e9f2a17427b49ef363204733b6f114e417d72", 336),
    "aimv2_1b": ("aimv2_1b_patch14_224.apple_pt", "a87c9711a206d5394ec251f5290d676151608bb5", None),
    "eva02_e14": ("eva02_enormous_patch14_clip_224.laion2b_plus", "201ef5ae391b805d9ee57b4b432b897916281859", None),
}
I = D.REPO / "tailor_data" / "work" / "idsets"


def subset() -> pd.DataFrame:
    """(source, sha1, identity, part) rows: part 'train' (identity means) or 'cv' (CV trial faces)."""
    rng = np.random.default_rng(0)
    with snapshot(member_snapshot(P027)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr = D.rows_table("face").reset_index(drop=True)
    m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
    cv = fr.iloc[np.unique(trials.face[m])].assign(part="cv")
    tr = fr[~fr.identity.isin(held) & ~fr.aug]
    savb = set((I / "vb2_southasia_s2.txt").read_text().split())
    sa = set((I / "vox2dev_southasia.txt").read_text().split())

    def ids(mask, n=None):
        u = np.array(sorted(tr.identity[mask].unique()))
        return set(u if n is None or n >= len(u) else rng.choice(u, n, replace=False))

    v2 = tr.source.str.startswith("vox2dev").to_numpy()
    vb = (tr.source == "voxblink2").to_numpy()
    picks = [(ids((tr.source == "challenge").to_numpy()), 8), (ids((tr.source == "mavv1").to_numpy()), 4),
             (ids(v2 & ~tr.identity.isin(sa).to_numpy(), 1500) | ids(v2 & tr.identity.isin(sa).to_numpy()), 3),
             (ids(vb & tr.identity.isin(savb).to_numpy(), 1500), 4), (ids(vb & ~tr.identity.isin(savb).to_numpy(), 500), 4)]
    parts = [tr[tr.identity.isin(s)].sample(frac=1.0, random_state=0).groupby("identity").head(k) for s, k in picks]
    out = pd.concat([*parts, cv.assign(part="cv")]).drop_duplicates(["source", "sha1"])
    out["part"] = out["part"].fillna("train")
    return out[["source", "sha1", "identity", "part"]].reset_index(drop=True)


def _load(job):
    from tailor.extract import load_item

    row, want = job
    it = load_item((row, "fgen"))
    if it.get("error") or "face" not in it:
        return None, it.get("error", "no face")
    if it["sha1"] != want:
        return None, f"sha1 {it['sha1']} != {want}"
    return it["face"]["r224"], ""


def load_inputs(s: pd.DataFrame) -> np.ndarray:
    path = OUT / "r224.npy"
    if path.exists():
        x = np.load(path, mmap_mode="r")
        if len(x) == len(s):
            return x
    jobs = []
    for src, g in s.groupby("source", sort=False):
        items = pd.read_parquet(D.FEAT / src / "items_face.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(D.FEAT / src / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(g.sha1)
        for i, u, sha in zip(g.index, uid, g.sha1):
            jobs.append((i, {**man.loc[u].to_dict(), "uid": u, "sha1": ""}, sha))
    x = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(len(s), 224, 224, 3))
    from tailor.extract import _init_worker

    errs = 0
    with Pool(6, initializer=_init_worker) as pool:
        for k, (r, e) in enumerate(pool.imap(_load, [(j[1], j[2]) for j in jobs], chunksize=8)):
            if r is None:
                errs += 1
                print(f"  error {jobs[k][1]['uid']}: {e}", flush=True)
                assert errs <= 20, "too many load errors"
            else:
                x[jobs[k][0]] = r
            if k % 2000 == 0:
                print(f"  loaded {k} / {len(jobs)}", flush=True)
    x.flush()
    del x
    path.with_suffix(".tmp.npy").rename(path)
    return np.load(path, mmap_mode="r")


def run_model(key: str, x: np.ndarray) -> np.ndarray:
    import timm
    import torch

    name, rev, size = CANDS[key]
    kw = {"dynamic_img_size": True} if size else {}
    m = timm.create_model(name, pretrained=True, pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"}, **kw)
    m = m.half().cuda().eval()
    c = m.pretrained_cfg
    size = size or c["input_size"][1]
    mu = torch.tensor(c["mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(c["std"], device="cuda").view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for a in range(0, len(x), 32):
            t = torch.from_numpy(np.ascontiguousarray(x[a : a + 32])).cuda().permute(0, 3, 1, 2).float() / 255.0
            if size != 224:
                t = torch.nn.functional.interpolate(t, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
            y = m(((t - mu) / sd).half()).float()
            out.append(torch.nn.functional.normalize(y.flatten(1), dim=-1).cpu().numpy())
            if a % 6400 == 0:
                print(f"  [{key}] {a} / {len(x)}", flush=True)
    meta = {"checkpoint": f"hf:timm/{name}@{rev}", "input": size, "mean": c["mean"], "std": c["std"],
            "dim": int(out[0].shape[1]), "date": datetime.now(timezone.utc).isoformat()}
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float16), meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = subset()
    s.to_parquet(OUT / "subset.parquet")
    print(f"subset: {len(s)} faces, {s[s.part == 'train'].identity.nunique()} training ids; "
          f"{s.groupby(['part', 'source']).size().to_dict()}", flush=True)
    x = load_inputs(s)
    # parity: the stored inputs reproduce a cached encoder (clip_vitl14 recipe = r224, CLIP mean/std)
    from tailor.general import FaceGeneralGPU

    g = FaceGeneralGPU()
    k = np.r_[0:32, len(s) - 32 : len(s)]
    got = g([{"r224": np.ascontiguousarray(x[i])} for i in k])["clip_vitl14"].astype(np.float32)
    ref = np.concatenate([D.gather(r.source, "clip_vitl14", np.array([r.sha1])) for r in s.iloc[k].itertuples()])
    c = (got * ref).sum(1) / np.linalg.norm(got, axis=1)
    print(f"parity clip_vitl14 on stored inputs: min cos {c.min():.4f}", flush=True)
    assert c.min() >= 0.999
    del g
    for key in sys.argv[1:] or list(CANDS):
        d = OUT / key
        if (d / "emb.npy").exists():
            print(f"[{key}] done already", flush=True)
            continue
        try:
            e, meta = run_model(key, x)
        except Exception as err:  # noqa: BLE001  (e.g. CUDA OOM for the 4.4B model)
            print(f"[{key}] FAILED {type(err).__name__}: {err}", flush=True)
            import torch

            gc.collect()
            torch.cuda.empty_cache()
            continue
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "emb.npy", e)
        s[["source", "sha1"]].to_parquet(d / "index.parquet")
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"[{key}] done, dim {meta['dim']}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
