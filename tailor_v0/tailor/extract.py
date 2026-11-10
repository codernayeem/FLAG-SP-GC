"""Extract every encoder for one source, resumably, in two GPU passes.

    python -m tailor.extract <source> [--pass all|voice|face|finalize] [--limit N] [--workers 12]

Face and voice models never share a process: together they overfill the 12 GB card, and WSL then
pages GPU memory to system RAM (3-5x slower). `--pass all` runs, each in its own subprocess:
  voice     language ID first for external sources (top-1 Bengali -> the item is dropped, face and
            voice), then every voice encoder
  face      every face encoder, skipping items the voice pass dropped
  finalize  parts -> flag.features.cache layout per encoder:
            features/<source>/<encoder>/{index.parquet, emb.npy (float16), meta.json[, windows.*]}
            plus items_face.parquet, items_voice.parquet, dropped.parquet, errors.parquet

CPU worker processes read and decode items (image, wav, or the needed stream of an mp4 zip member),
hash the bytes (sha1), resize images, and run VAD + windowing + fbank. Parts are written every
--part items to features/<source>/_parts_<pass>/<k>/ and skipped on restart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from tailor import paths, sources

# Without expandable segments the caching allocator fragments over the many segment shapes and
# reserves more than the card holds; WSL then pages GPU memory to system RAM and calls stall.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WATCHDOG_S = 600  # no decoded item for this long -> abort (a lost task would otherwise hang imap)

_ZIPS: dict[str, zipfile.ZipFile] = {}
PASSES = ("voice", "face", "vattr", "fattr", "fgen", "fgen2", "vgen", "vgen2", "vgen3", "fgen3", "vgen4", "vgen5", "fgen4", "vgen6", "fgen5", "fgen6", "fgen7", "vgen7")
# attribute passes (age / gender / language models, tailor.attributes) reuse the decoding of the
# embedding passes but run separately, so finished embeddings are never recomputed
MODALITY_OF = {"voice": "voice", "vattr": "voice", "face": "face", "fattr": "face", "fgen": "face", "fgen2": "face", "vgen": "voice", "vgen2": "voice", "vgen3": "voice",
               "fgen3": "face", "vgen4": "voice", "vgen5": "voice", "fgen4": "face", "vgen6": "voice", "fgen5": "face", "fgen6": "face", "fgen7": "face", "vgen7": "voice"}  # fgen3 / vgen4: tailor_v7 E6 (2026-10-25); vgen5: E7; fgen4: tailor_v8; vgen6: tailor_v9; fgen5, fgen6: tailor_v10; fgen7: tailor_v11
ATTR_OUTPUTS = ("mivolo_v2", "insightface_genderage", "audeering_age_gender", "moorlee_gender",
                "commonlanguage_lid", "commonlanguage_lid_probs")


# ---------------------------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------------------------
def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def _read_bytes(row: dict) -> bytes:
    if row["loader"] == "zip":
        z = _ZIPS.get(row["container"])
        if z is None:
            z = _ZIPS[row["container"]] = zipfile.ZipFile(row["container"])
        return z.read(row["ref"])
    with open(row["ref"], "rb") as fh:
        return fh.read()


def load_item(job: tuple[dict, str]) -> dict:
    """Worker: decode what one pass needs from one manifest row. Never raises."""
    from tailor.media import (
        canonical_segments,
        decode_mp4,
        face_prep,
        fbank,
        load_audio_bytes,
        load_image_bytes,
    )

    row, which = job
    base = MODALITY_OF[which]
    out = {"uid": row["uid"], "error": ""}
    try:
        data = _read_bytes(row)
        out["sha1"] = row.get("sha1") or hashlib.sha1(data).hexdigest()
        rgb = wav = None
        if row["modality"] == "av":
            dec = decode_mp4(data, want_face=base == "face", want_voice=base == "voice")
            rgb, wav, out["n_frames"] = dec.get("rgb"), dec.get("wav"), dec.get("n_frames", 0)
        elif base == "face":
            rgb = load_image_bytes(data)
        else:
            wav = load_audio_bytes(data)
        if wav is not None:
            if row["loader"] == "file_shift":
                from flag.features.voice import degrade

                wav, out["shift"] = degrade(wav, out["sha1"])
            out["wav"], out["dur"] = wav, len(wav) / 16000
            if which in ("voice", "vgen3", "vgen4", "vgen5", "vgen6"):  # attribute models take the whole clip; no VAD / windows
                segs, st = canonical_segments(wav)
                out.update(st)
                out["segs"] = segs
                if which not in ("vgen4", "vgen5", "vgen6"):  # ReDimNet (v1, v2), ECAPA2 take the raw waveform (own mel front end)
                    out["fbank"] = [fbank(x) for x in segs]
        if rgb is not None:
            out["img_h"], out["img_w"] = rgb.shape[:2]
            out["face"] = face_prep(rgb)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        for k in ("face", "wav", "segs", "fbank"):
            out.pop(k, None)
    return out


# ---------------------------------------------------------------------------------------------
# Part store
# ---------------------------------------------------------------------------------------------
class PartStore:
    def __init__(self, root: Path, which: str):
        self.dir = root / f"_parts_{which}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def parts(self) -> list[Path]:
        return sorted(p for p in self.dir.iterdir() if p.is_dir() and (p / "DONE").exists())

    def done_uids(self) -> set[str]:
        done: set[str] = set()
        for p in self.parts():
            done.update(pd.read_parquet(p / "uids.parquet").uid)
        return done

    def table(self, kind: str) -> pd.DataFrame:
        tabs = [pd.read_parquet(p / f"{kind}.parquet") for p in self.parts() if (p / f"{kind}.parquet").exists()]
        return pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=["uid"])

    def write(self, rows: list[dict], out: dict, dropped: list, errors: list, uids: list) -> None:
        k = len(list(self.dir.iterdir()))
        d = self.dir / f"{k:06d}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        if rows:
            pd.DataFrame(rows).to_parquet(d / "items.parquet", index=False)
            for n, (emb, wins) in out.items():
                dt = np.float32 if n in ("face_attr", "face_quality") else np.float16
                np.save(d / f"e_{n}.npy", np.asarray(emb, dt))
                if wins:
                    np.save(d / f"w_{n}.npy", np.concatenate(wins).astype(np.float16))
        if dropped:
            pd.DataFrame(dropped).to_parquet(d / "dropped.parquet", index=False)
        if errors:
            pd.DataFrame(errors).to_parquet(d / "errors.parquet", index=False)
        pd.DataFrame({"uid": uids}).to_parquet(d / "uids.parquet", index=False)
        # 2026-10-28: a shutdown left two vgen5 parts with DONE but truncated arrays; flush the data before DONE
        for f in d.iterdir():
            with open(f, "rb") as fh:
                os.fsync(fh.fileno())
        (d / "DONE").write_text("ok")


class PartBuffer:
    """Accumulates process() results until a part is written."""

    def __init__(self):
        self.rows: list = []
        self.out: dict[str, tuple[list, list]] = {}
        self.dropped: list = []
        self.errors: list = []
        self.uids: list = []

    def add(self, res: dict) -> None:
        self.rows += res["rows"]
        self.dropped += res["dropped"]
        self.errors += res["errors"]
        self.uids += res["uids"]
        for n, (emb, wins) in res["out"].items():
            e, w = self.out.setdefault(n, ([], []))
            e.append(emb)
            w.extend(wins)

    def flush(self, store: PartStore) -> dict:
        out = {n: (np.concatenate(e), w) for n, (e, w) in self.out.items()}
        store.write(self.rows, out, self.dropped, self.errors, self.uids)
        counts = {"items": len(self.rows), "dropped": len(self.dropped), "errors": len(self.errors)}
        self.__init__()
        return counts


# ---------------------------------------------------------------------------------------------
# GPU side
# ---------------------------------------------------------------------------------------------
# Language sampling (user decision 2026-10-01): VoxCeleb2 dev keeps every non-English item but only
# 10% of the English ones (language = VoxLingua107 top-1, which already runs on every voice). The
# keep/drop decision is a function of the content hash, so it is the same in every pass.
ENGLISH_KEEP = {"vox2dev": 0.10}


def english_fraction(source: str) -> float | None:
    return ENGLISH_KEEP.get(source.rsplit("_", 1)[0])


# VoxLingua107 labels much accented English in VoxCeleb2 as Welsh ('cy', ~133k clips; real Welsh
# speakers are very rare there), so 'cy' counts as English for the sampling rule (user 2026-10-05)
ENGLISH_LIKE = {"en", "cy"}


def is_english(label: str) -> bool:
    return label.split(":")[0].strip().lower() in ENGLISH_LIKE


def keep_english(sha1: str, fraction: float) -> bool:
    return int(sha1[:8], 16) / 0x100000000 < fraction


def sampled_out(source: str, root: Path) -> set[str]:
    """uids of English items the sampling rule removes (from the voice pass's LID labels)."""
    frac = english_fraction(source)
    if frac is None:
        return set()
    v = PartStore(root, "voice").table("items")
    if not len(v) or "lid" not in v:
        return set()
    drop = v.lid.map(lambda x: isinstance(x, str) and is_english(x)) & ~v.sha1.map(lambda h: keep_english(h, frac))
    return set(v.uid[drop])


def is_bengali(label: str) -> bool:
    return label.split(":")[0].strip().lower() in {"bn", "bengali"}


def process(batch: list[dict], which: str, models: dict, external: bool) -> dict:
    from tailor.encoders import TIMER

    errors = [{"uid": b["uid"], "error": b["error"], "pass": which} for b in batch if b["error"]]
    ok = [b for b in batch if not b["error"]]
    rows, out, dropped = [], {}, []
    if which == "voice":
        lid_of: dict[str, tuple[str, float]] = {}
        if external and ok:
            for b, r in zip(ok, TIMER("lid", models["lid"], [b["wav"] for b in ok]), strict=True):
                lid_of[b["uid"]] = r
            dropped = [{"uid": b["uid"], "sha1": b["sha1"], "lid": lid_of[b["uid"]][0], "p_bn": lid_of[b["uid"]][1]}
                       for b in ok if is_bengali(lid_of[b["uid"]][0])]
            ok = [b for b in ok if not is_bengali(lid_of[b["uid"]][0])]
            frac = models.get("english_fraction")
            if frac is not None:  # sampled-out English is neither embedded nor kept (saves GPU time)
                gone = [b for b in ok if is_english(lid_of[b["uid"]][0]) and not keep_english(b["sha1"], frac)]
                dropped += [{"uid": b["uid"], "sha1": b["sha1"], "lid": lid_of[b["uid"]][0],
                             "p_bn": lid_of[b["uid"]][1], "reason": "english_sampled"} for b in gone]
                ok = [b for b in ok if b not in gone]
        if ok:
            out = models["voice"](ok)
            for b in ok:
                lab, pbn = lid_of.get(b["uid"], ("", float("nan")))
                rows.append({"uid": b["uid"], "sha1": b["sha1"], "dur": b["dur"], "speech": b["speech"],
                             "n_win": b["n_win"], "lid": lab, "p_bn": pbn, "shift": b.get("shift", "")})
    elif which in ("vattr", "fattr", "fgen", "fgen2", "fgen3", "fgen4", "fgen5", "fgen6", "fgen7", "vgen", "vgen2", "vgen7"):
        if ok:
            res = models[which]([b if which in ("vattr", "vgen", "vgen2", "vgen7") else b["face"] for b in ok])  # fgen: general vision
            out = {n: (e, []) for n, e in res.items()}
            for b in ok:
                rows.append({"uid": b["uid"], "sha1": b["sha1"], "dur": b.get("dur", float("nan")),
                             "img_h": b.get("img_h", 0), "img_w": b.get("img_w", 0)})
    elif which in ("vgen3", "vgen4", "vgen5", "vgen6"):  # vgen3 VoxBlink2 WeSpeaker encoders: windowed like the voice pass, no LID (already done)
        if ok:
            out = models[which](ok)
            for b in ok:
                rows.append({"uid": b["uid"], "sha1": b["sha1"], "dur": b["dur"], "speech": b["speech"],
                             "n_win": b["n_win"]})
    else:
        if ok:
            emb = models["face"]([b["face"] for b in ok])
            out = {n: (e, []) for n, e in emb.items()}
            for b in ok:
                rows.append({"uid": b["uid"], "sha1": b["sha1"], "img_h": b["img_h"], "img_w": b["img_w"],
                             "n_frames": b.get("n_frames", 0), "aligned": b["face"]["aligned"]})
    return {"rows": rows, "out": out, "dropped": dropped, "errors": errors, "uids": [b["uid"] for b in batch]}


def load_models(which: str, external: bool) -> tuple[dict, dict]:
    from tailor.encoders import FaceGPU, LangId, VoiceGPU, cap_gpu_memory

    cap_gpu_memory()
    if which == "fgen":
        from tailor.general import FaceGeneralGPU

        m = FaceGeneralGPU()
        return {which: m}, m.meta
    if which == "fgen2":
        from tailor.general2 import FaceGeneral2GPU

        m = FaceGeneral2GPU()
        return {which: m}, m.meta
    if which == "vgen":
        from tailor.voice_general import VoiceGeneralGPU

        m = VoiceGeneralGPU()
        return {which: m}, m.meta
    if which == "fgen3":
        from tailor.general3 import FaceGeneral3GPU

        m = FaceGeneral3GPU()
        return {which: m}, m.meta
    if which == "fgen4":
        from tailor.general4 import FaceGeneral4GPU

        m = FaceGeneral4GPU()
        return {which: m}, m.meta
    if which == "fgen5":
        from tailor.general5 import FaceGeneral5GPU

        m = FaceGeneral5GPU()
        return {which: m}, m.meta
    if which == "fgen6":
        from tailor.general6 import FaceGeneral6GPU

        m = FaceGeneral6GPU()
        return {which: m}, m.meta
    if which == "fgen7":
        from tailor.general7 import FaceGeneral7GPU

        m = FaceGeneral7GPU()
        return {which: m}, m.meta
    if which == "vgen4":
        from tailor.voice_redim import VoiceRedimGPU

        m = VoiceRedimGPU()
        return {which: m}, m.meta
    if which == "vgen6":
        from tailor.voice_ecapa2 import VoiceEcapa2GPU

        m = VoiceEcapa2GPU()
        return {which: m}, m.meta
    if which == "vgen5":
        from tailor.voice_redim2 import VoiceRedim2GPU

        m = VoiceRedim2GPU()
        return {which: m}, m.meta
    if which == "vgen3":
        from tailor.voice_vb2 import VoiceVB2GPU

        m = VoiceVB2GPU()
        return {which: m}, m.meta
    if which == "vgen7":
        from tailor.voice_general import VoiceEmotionGPU

        m = VoiceEmotionGPU()
        return {which: m}, m.meta
    if which == "vgen2":
        from tailor.voice_general import VoiceLayersGPU

        m = VoiceLayersGPU()
        return {which: m}, m.meta
    if which in ("vattr", "fattr"):
        from tailor.attributes import FaceAttrGPU, VoiceAttrGPU

        m = VoiceAttrGPU() if which == "vattr" else FaceAttrGPU()
        return {which: m}, m.meta
    if which == "face":
        f = FaceGPU()
        return {"face": f}, f.meta
    v = VoiceGPU()
    seg = ("16 kHz mono; Silero VAD (fallback to full clip if < 1 s speech); clips <= 6 s whole "
           "(centre-trimmed to a multiple of 0.1 s), else 3 s windows / 1.5 s hop; "
           "clip = L2(mean of L2 segment embeddings)")
    meta = {k: ({"preprocessing": seg, **m} if k != "ecapa_org" else dict(m)) for k, m in v.meta.items()}
    models = {"voice": v}
    if external:
        models["lid"] = LangId()
    return models, meta


def run_pass(source: str, which: str, manifest: pd.DataFrame, a, say) -> None:
    root = paths.features(source)
    store = PartStore(root, which)
    external = bool(manifest.external.any())
    wanted = manifest[manifest.modality.isin((MODALITY_OF[which], "av"))]
    skip = store.done_uids()
    if getattr(a, "retry_errors", False):
        e = store.table("errors")
        # content errors (no audio stream, too short) are permanent and are missing from every encoder alike
        errs = set(e.uid[~e.error.str.startswith("ValueError")]) if len(e) else set()
        # an item redone in a later part is no longer missing; finalize reads only the items tables
        skip -= errs - set(store.table("items").uid)
        say(f"[{which}] retrying {len(errs & set(wanted.uid))} items recorded as errors")
    if which in ("vattr", "fattr", "vgen", "vgen2", "vgen3", "vgen4", "vgen5", "vgen6", "vgen7") and external:
        # attribute models only see what the voice pass (language ID) kept: no Bengali ever
        need = set(manifest.uid[manifest.modality.isin(("voice", "av"))])
        if not need <= PartStore(root, "voice").done_uids():
            raise RuntimeError(f"{source}: run the voice pass (language ID) before the {which} pass")
    if which != "voice" and external:
        # items the voice pass dropped (Bengali, sampled-out English) are skipped; items embedded
        # before a sampling rule existed are skipped too (finalize removes them from the caches)
        skip |= set(PartStore(root, "voice").table("dropped").uid) | sampled_out(source, root)
    todo = wanted[~wanted.uid.isin(skip)]
    if which in ("fgen", "fgen2", "fgen3", "fgen4", "fgen5", "fgen6", "fgen7"):
        # added 2026-10-06: one item per face content (MAV repeats frames) and only faces the face pass kept
        # read from the face parts, not items_face.parquet: that is only rewritten by finalize, so faces of a growing
        # source (voxblink2) embedded since the last finalize were skipped (fixed 2026-10-08)
        kept = PartStore(root, "face").table("items")[["uid", "sha1"]].drop_duplicates("sha1")
        todo = todo[todo.uid.isin(set(kept.uid))]
    say(f"[{which}] {len(wanted)} items, {len(wanted) - len(todo)} done or dropped, {len(todo)} to do")
    if not len(todo):
        return
    if (manifest.loader == "file_shift").any() and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found: the codec degradation needs it")
    models, meta = load_models(which, external)
    models["english_fraction"] = english_fraction(source)
    (root / f"encoders_meta_{which}.json").write_text(json.dumps(meta, indent=1, default=str))
    rows = todo.to_dict("records")
    sem = threading.BoundedSemaphore(a.inflight)  # Pool.imap consumes its input eagerly

    def feed():
        for r in rows:
            sem.acquire()
            yield (r, which)

    stats = {"items": 0, "dropped": 0, "errors": 0}
    batch: list[dict] = []
    pb = PartBuffer()
    n, t = 0, time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
        it = pool.imap_unordered(load_item, feed(), chunksize=1)  # >1 returns a plain generator (no timeout)
        while n < len(rows):
            try:
                item = it.next(timeout=WATCHDOG_S)
            except mp.TimeoutError as e:
                raise RuntimeError(f"no item from the workers for {WATCHDOG_S} s; aborting (restart resumes)") from e
            batch.append(item)
            n += 1
            if len(batch) >= a.batch or n == len(rows):
                pb.add(process(batch, which, models, external))
                for _ in batch:
                    sem.release()
                batch = []
            if len(pb.uids) >= a.part or n == len(rows):
                for k, v in pb.flush(store).items():
                    stats[k] += v
                from tailor.encoders import TIMER

                rate = n / max(time.time() - t, 1e-9)
                tt = {k: round(v) for k, v in sorted(TIMER.t.items(), key=lambda kv: -kv[1])}
                say(f"[{which}] {n}/{len(rows)}, {rate:.1f}/s, eta {(len(rows) - n) / max(rate, 1e-9) / 3600:.2f} h, {stats}, gpu_s={tt}")


def finalize(source: str, manifest: pd.DataFrame, only: str | None = None) -> dict:
    """Parts of both passes -> flag cache layout per encoder + item tables.
    only: finalize just that pass (its items table and caches); leaves everything else untouched."""
    from flag.features import cache
    from flag.ledger import git_sha

    root = paths.features(source)
    info = manifest.drop(columns=["loader", "ref", "container", "sha1", "modality"], errors="ignore")
    report: dict = {"source": source}
    dropped = set(PartStore(root, "voice").table("dropped").uid) | sampled_out(source, root)
    if bool(manifest.external.any()):
        need = set(manifest.uid[manifest.modality.isin(("voice", "av"))])
        missing = need - PartStore(root, "voice").done_uids()
        if missing:
            raise RuntimeError(f"{source}: voice pass (language ID) incomplete, {len(missing)} items missing")
    for which in PASSES:
        if only and which != only:
            continue
        store = PartStore(root, which)
        parts = store.parts()
        if not parts:
            continue
        mfile = root / f"encoders_meta_{which}.json"
        meta = json.loads(mfile.read_text()) if mfile.exists() else {}
        items = store.table("items")
        if not len(items):
            continue
        items["_part_row"] = np.arange(len(items))
        items = items[~items.uid.isin(dropped)].reset_index(drop=True)  # Bengali (LID) never kept
        items = items.merge(info, on="uid", how="left", suffixes=("", "_m"))
        items.drop(columns="_part_row").to_parquet(root / f"items_{which}.parquet", index=False)
        keep = (~items.sha1.duplicated()).to_numpy()  # one row per content (dev copies share it)
        report[f"{which}_items"], report[f"{which}_unique_sha1"] = len(items), int(keep.sum())
        extra = [c for c in ("identity", "split", "lists", "gender", "aug", "video", "clip", "lang_folder",
                             "lid", "p_bn", "dur", "n_win", "aligned") if c in items]
        idx = pd.concat([items.loc[keep, ["sha1", "uid"]].rename(columns={"uid": "path"}).reset_index(drop=True),
                         items.loc[keep, extra].reset_index(drop=True)], axis=1)
        rows_in_parts = items._part_row.to_numpy()
        n_part_rows = len(store.table("items"))
        from tailor.encoders import FACE_OUTPUTS, VOICE_OUTPUTS
        from tailor.general import GEN_OUTPUTS
        from tailor.general2 import GEN2_OUTPUTS
        from tailor.voice_general import VGEN2_OUTPUTS, VGEN7_OUTPUTS, VGEN_OUTPUTS
        from tailor.general3 import GEN3_OUTPUTS
        from tailor.general4 import GEN4_OUTPUTS
        from tailor.general5 import GEN5_OUTPUTS
        from tailor.general6 import GEN6_OUTPUTS
        from tailor.general7 import GEN7_OUTPUTS
        from tailor.voice_redim import VGEN4_OUTPUTS
        from tailor.voice_redim2 import VGEN5_OUTPUTS
        from tailor.voice_ecapa2 import VGEN6_OUTPUTS
        from tailor.voice_vb2 import VGEN3_OUTPUTS

        # only the current encoder set OF THIS PASS (older face parts hold a discarded vggface_fc7; the
        # current one comes from the fgen pass and must not be overwritten by those)
        allowed = {"voice": VOICE_OUTPUTS, "face": FACE_OUTPUTS, "fgen": GEN_OUTPUTS, "fgen2": GEN2_OUTPUTS, "vgen": VGEN_OUTPUTS, "vgen2": VGEN2_OUTPUTS, "vgen3": VGEN3_OUTPUTS,
                   "fgen3": GEN3_OUTPUTS, "fgen4": GEN4_OUTPUTS, "fgen5": GEN5_OUTPUTS, "fgen6": GEN6_OUTPUTS, "fgen7": GEN7_OUTPUTS, "vgen4": VGEN4_OUTPUTS, "vgen5": VGEN5_OUTPUTS, "vgen6": VGEN6_OUTPUTS, "vgen7": VGEN7_OUTPUTS}.get(which, ATTR_OUTPUTS)
        names = sorted({f.name[2:-4] for p in parts for f in p.glob("e_*.npy")} & set(allowed))
        for n in names:
            arr = np.concatenate([np.load(p / f"e_{n}.npy") for p in parts if (p / f"e_{n}.npy").exists()])
            if len(arr) != n_part_rows:
                raise RuntimeError(f"{source}/{n}: {len(arr)} rows vs {n_part_rows} part rows")
            emb = arr[rows_in_parts[keep]]  # one copy; parts are already float16 (attrs float32)
            del arr
            m = {**meta.get(n, {}), "source": source, "git_sha": git_sha(), "tailor": "tailor_v0"}
            d = cache.write(n, idx, emb, m, root)
            del emb
            wins = [p / f"w_{n}.npy" for p in parts if (p / f"w_{n}.npy").exists()]
            if wins:
                w = np.concatenate([np.load(x) for x in wins])
                all_nwin = store.table("items").n_win.to_numpy().astype(int)
                if len(w) != all_nwin.sum():
                    raise RuntimeError(f"{source}/{n}: window count mismatch")
                own_part = np.repeat(np.arange(len(all_nwin)), all_nwin)  # part row of each window
                pos = np.full(len(all_nwin), -1)
                pos[rows_in_parts] = np.arange(len(items))
                own = pos[own_part]  # item row of each window, -1 if the item was dropped
                sel = own >= 0
                sel[sel] = keep[own[sel]]
                np.save(d / "windows.npy", w[sel])
                pd.DataFrame({"sha1": items.sha1.to_numpy()[own[sel]]}).to_parquet(d / "windows.parquet", index=False)
            report[f"{n}_rows"] = int(keep.sum())
    if only:
        (root / f"extract_report_{only}.json").write_text(json.dumps(report, indent=1, default=str))
        return report
    for kind in ("dropped", "errors"):
        df = pd.concat([PartStore(root, w).table(kind) for w in PASSES], ignore_index=True)
        if kind == "dropped":
            # one schema: every removed item with a reason. Items embedded before the English
            # sampling rule existed are removed here (sampled_out) and listed too.
            if "reason" not in df:
                df["reason"] = None
            df["reason"] = df["reason"].fillna("bengali_lid")
            late = sorted(sampled_out(source, root) - set(df.uid))
            if late:
                v = PartStore(root, "voice").table("items").set_index("uid")
                df = pd.concat([df, pd.DataFrame({"uid": late, "sha1": v.loc[late, "sha1"].to_numpy(),
                                                  "lid": v.loc[late, "lid"].to_numpy(),
                                                  "p_bn": v.loc[late, "p_bn"].to_numpy(),
                                                  "reason": "english_sampled"})], ignore_index=True)
            report["dropped_by_reason"] = df["reason"].value_counts().to_dict()
        df.to_parquet(root / f"{kind}.parquet", index=False)
        report[kind] = len(df)
    (root / "extract_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def _source(name: str) -> str:
    if name in sources.ALL_SOURCES or name.startswith("lists_"):
        return name
    raise argparse.ArgumentTypeError(f"unknown source {name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=_source)
    ap.add_argument("--pass", dest="which", default="all", choices=["all", "voice", "face", "vattr", "fattr", "fgen", "fgen2", "vgen", "vgen2", "vgen3", "fgen3", "vgen4", "vgen5", "fgen4", "vgen6", "fgen5", "fgen6", "fgen7", "vgen7", "finalize", "finalize_fgen", "finalize_fgen2", "finalize_vgen", "finalize_vgen2", "finalize_vgen3", "finalize_fgen3", "finalize_vgen4", "finalize_vgen5", "finalize_fgen4", "finalize_vgen6", "finalize_fgen5", "finalize_fgen6", "finalize_fgen7", "finalize_vgen7"])
    ap.add_argument("--limit", type=int, default=0, help="pilot: evenly spread sample of N items")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--part", type=int, default=512, help="items per part file (small: WSL restarts lose at most one part)")
    ap.add_argument("--inflight", type=int, default=768, help="max decoded items waiting for the GPU")
    ap.add_argument("--retry-errors", action="store_true",
                    help="redo items this pass recorded as transient errors (out of memory, read errors); 2026-10-12")
    a = ap.parse_args(argv)
    os.environ.setdefault("FLAG_SB_SAVEDIR", os.path.expanduser("~/.cache/tailor_models/sb_ecapa"))

    if a.which == "all":  # each pass in a fresh process so GPU memory is released in between
        base = [sys.executable, "-m", "tailor.extract", a.source, "--limit", str(a.limit), "--workers",
                str(a.workers), "--batch", str(a.batch), "--part", str(a.part), "--inflight", str(a.inflight)]
        for w in ("voice", "vattr", "face", "fattr", "finalize"):
            rc = subprocess.run([*base, "--pass", w]).returncode
            if rc:
                return rc
        return 0

    t0 = time.time()
    manifest = sources.build(a.source)
    if a.limit:
        step = max(1, len(manifest) // a.limit)
        manifest = manifest.iloc[::step].iloc[: a.limit].reset_index(drop=True)
    root = paths.features(a.source)
    root.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(root / "manifest.parquet", index=False)
    log = open(paths.logs() / f"extract_{a.source}.log", "a")

    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{a.source}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    if a.which in PASSES:
        run_pass(a.source, a.which, manifest, a, say)
    else:
        rep = finalize(a.source, manifest, only=a.which[len("finalize_"):] if a.which.startswith("finalize_") else None)
        rep["minutes"] = round((time.time() - t0) / 60, 1)
        say(f"finalized: {json.dumps(rep)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
