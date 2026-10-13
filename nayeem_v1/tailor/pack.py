"""Build the flat Kaggle pack `nsub20-tailor-pack` from flag27_embeddings_tailor_v0 (no training, I/O only).

Flat layout (no sub-folders, so the Kaggle CLI uploads files directly without zipping to C:):
  <src>__<enc>__emb.npy        float16 (rows, dim), one row per unique file content, unchanged from tailor_v0
  <src>__<enc>__idx.parquet    sha1, emb_row
  <src>__pairs.parquet         training pairs: face_sha1, voice_sha1, identity, video, lang (external + FLAG train)
  dev__pairs.parquet           list, pair_id, face_sha1, voice_sha1 in official list order (no labels)
  train__gender.parquet        FLAG train identity -> gender
  challenge__vggfc7__*         master-embedding VGGFace fc7 for FLAG train + dev, re-keyed by sha1

python nayeem_sub20/tailor/pack.py [out_dir]
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TV = REPO / "flag27_embeddings_tailor_v0" / "features"
MASTER = REPO / "nym_data" / "master_embeddings_kaggle"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("pack")

FACE = ["facenet", "senet50_vggface2", "arcface_r100", "mivolo_v2"]
VOICE = ["wespeaker_r293", "wespeaker_r34", "ecapa_sb", "ecapa_org", "audeering_age_gender"]
SOURCES = ["challenge", "mavv1", "mavv2", "mavv3", "vox2test", "vox1test", "voxblink2"] + \
          [f"vox2dev_{i}" for i in range(1, 7)]
MAV_FACES_PER_VOICE = 4
LISTS = {"no_gender_English": ("no_gender", "English"), "no_gender_Bangla": ("no_gender", "Bangla"),
         "gender_English": ("gender", "English"), "gender_Bangla": ("gender", "Bangla")}


def link(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def strip(uid: pd.Series) -> pd.Series:
    return uid.str.replace(r"^(face|voice):", "", regex=True)


def ext_pairs(src: str, rng: np.random.Generator) -> pd.DataFrame:
    f = pd.read_parquet(TV / src / "items_face.parquet")
    v = pd.read_parquet(TV / src / "items_voice.parquet")
    lang = v.get("lid", pd.Series([""] * len(v))).fillna("").astype(str).str.split(":").str[0]
    v = v.assign(lang=lang.values)
    if src.startswith("mav"):  # many frames per video: pair each voice with up to K distinct frames of its video
        f = f.drop_duplicates(["video", "sha1"])
        groups = f.groupby("video").sha1.apply(np.array).to_dict()
        rows = []
        for r in v.itertuples():
            fs = groups.get(r.video)
            if fs is None:
                continue
            pick = rng.choice(fs, size=min(MAV_FACES_PER_VOICE, len(fs)), replace=False)
            rows += [(s, r.sha1, r.identity, r.video, r.lang) for s in pick]
        return pd.DataFrame(rows, columns=["face_sha1", "voice_sha1", "identity", "video", "lang"])
    f = f.assign(key=strip(f.uid))
    v = v.assign(key=strip(v.uid))
    j = f[["key", "sha1", "identity", "video"]].merge(v[["key", "sha1", "lang"]], on="key", suffixes=("_f", "_v"))
    return pd.DataFrame({"face_sha1": j.sha1_f, "voice_sha1": j.sha1_v, "identity": j.identity,
                         "video": j.video, "lang": j.lang})


def challenge_maps():
    f = pd.read_parquet(TV / "challenge" / "items_face.parquet")
    v = pd.read_parquet(TV / "challenge" / "items_voice.parquet")
    return dict(zip(strip(f.uid), f.sha1)), dict(zip(strip(v.uid), v.sha1)), f


class ShaMap:
    """uid -> sha1 from tailor items; files missing there (byte-duplicates) are hashed from dataset/."""

    def __init__(self, known: dict):
        self.known = known

    def map(self, rel: str) -> str:
        if rel not in self.known:
            import hashlib
            self.known[rel] = hashlib.sha1((REPO / "dataset" / rel).read_bytes()).hexdigest()
        return self.known[rel]


def flag_pairs():
    fm, vm, f = challenge_maps()
    fmap, vmap = ShaMap(fm).map, ShaMap(vm).map
    m = pd.read_csv(MASTER / "manifests" / "train_English.txt", sep=" ", header=None,
                    names=["pair_id", "label", "voice", "face", "spk", "n"])
    tr = pd.DataFrame({"face_sha1": ("train_set/train_set/" + m.face).map(fmap),
                       "voice_sha1": ("train_set/train_set/" + m.voice).map(vmap),
                       "identity": m.spk, "video": "", "lang": "en"})
    assert tr.notna().all().all(), "train manifest -> sha1 mapping incomplete"
    dev = []
    for name, (track, lang) in LISTS.items():
        d = pd.read_csv(MASTER / "manifests" / f"dev_{track}_{lang}_test.txt", sep=" ", header=None,
                        names=["pair_id", "voice", "face"])
        dev.append(pd.DataFrame({"list": name, "pair_id": d.pair_id,
                                 "face_sha1": (f"dev_set/{track}/" + d.face).map(fmap),
                                 "voice_sha1": (f"dev_set/{track}/" + d.voice).map(vmap)}))
    dev = pd.concat(dev, ignore_index=True)
    assert dev.notna().all().all(), "dev list -> sha1 mapping incomplete"
    g = f[f.split == "train"].drop_duplicates("identity")[["identity", "gender"]]
    return tr, dev, g


def vgg_pack(tr: pd.DataFrame, dev: pd.DataFrame):
    """Re-key master VGGFace fc7 (manifest row order) by face sha1."""
    d = MASTER / "face" / "vggface_fc7"
    blocks = [(pd.read_parquet(d / "train_real_vggface_fc7_4096d.parquet").to_numpy(np.float16), tr.face_sha1.values)]
    for name, (track, lang) in LISTS.items():
        x = pd.read_parquet(d / f"dev_{track}_{lang}_vggface_fc7_4096d.parquet").to_numpy(np.float16)
        blocks.append((x, dev[dev.list == name].face_sha1.values))
    X = np.concatenate([b[0] for b in blocks])
    s = np.concatenate([b[1] for b in blocks])
    _, first = np.unique(s, return_index=True)
    first = np.sort(first)
    np.save(OUT / "challenge__vggfc7__emb.npy", X[first])
    pd.DataFrame({"sha1": s[first], "emb_row": np.arange(len(first))}).to_parquet(OUT / "challenge__vggfc7__idx.parquet")
    return len(first)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tr, dev, g = flag_pairs()
    tr.to_parquet(OUT / "challenge__pairs.parquet")
    dev.to_parquet(OUT / "dev__pairs.parquet")
    g.to_parquet(OUT / "train__gender.parquet")
    print(f"challenge train pairs {len(tr)}, dev pairs {len(dev)}, vgg rows {vgg_pack(tr, dev)}", flush=True)
    for src in SOURCES:
        if src != "challenge":
            p = ext_pairs(src, rng)
            p.to_parquet(OUT / f"{src}__pairs.parquet")
            print(f"{src}: {len(p)} pairs, {p.identity.nunique()} ids", flush=True)
        for enc in FACE + VOICE:
            d = TV / src / enc
            if not (d / "emb.npy").exists():
                print(f"  missing {src}/{enc}")
                continue
            link(d / "emb.npy", OUT / f"{src}__{enc}__emb.npy")
            pd.read_parquet(d / "index.parquet", columns=["sha1", "emb_row"]).to_parquet(
                OUT / f"{src}__{enc}__idx.parquet")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"pack: {len(list(OUT.iterdir()))} files, {total / 1e9:.2f} GB at {OUT}")


if __name__ == "__main__":
    main()
