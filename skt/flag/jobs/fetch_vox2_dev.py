"""Kaggle GPU job: VoxCeleb2 DEV (~6k identities) streamed from Hugging Face, never stored whole.

The dev mp4 archive is one zip split into raw 30 GB parts (vox2_dev_mp4_partaa..ai, 249 GB), so it
is read as ONE continuous HTTP stream and unzipped on the fly (stream-unzip). For each identity at
most --videos videos x 1 clip are kept (frames at 1 fps, up to --frames, plus 16 kHz audio); every
other member is skipped while streaming. Clips that VoxLingua107 LID labels Bengali are dropped.
Then the same extraction as the other external jobs. Raw media lives in /tmp, never exported.

    python -m flag.jobs.fetch_vox2_dev [--videos 6] [--frames 3] [--max-ids 0] [--hours 6]

Source: https://huggingface.co/datasets/ProgramComputer/voxceleb (CC-BY-4.0). Gated by
config.ALLOW_EXTERNAL_DATA (user decision 2026-09-26).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from flag.data.external import require_external_allowed
from flag.data.index import INDEX_COLUMNS, sha1_file
from flag.jobs.fetch_vox2_test import LID, is_bengali

HF_REPO = "ProgramComputer/voxceleb"
PARTS = [f"vox2/vox2_dev_mp4_parta{c}" for c in "abcdefghi"]
WORK = Path("/tmp/vox2dev")
CHUNK = 16 * 2**20
SKIP_POOL5 = "--no-" + "pool5"  # pool5 for ~100k faces would be ~5.4 GB (output limit 20 GB)


def part_chunks(report: dict):
    import requests
    from huggingface_hub import hf_hub_url

    for part in PARTS:
        url = hf_hub_url(HF_REPO, part, repo_type="dataset")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            for chunk in r.iter_content(CHUNK):
                report["bytes"] = report.get("bytes", 0) + len(chunk)
                yield chunk
        report.setdefault("parts_done", []).append(part)


def convert(mp4: Path, stem: Path, frames: int) -> tuple[Path, list[Path]] | None:
    q = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4)]
    wav = stem.with_suffix(".flac")  # 16 kHz mono FLAC: kept as job output, ~3x smaller than wav
    try:
        subprocess.run([*q, "-ac", "1", "-ar", "16000", str(wav)], check=True)
        subprocess.run(
            [*q, "-vf", "fps=1", "-frames:v", str(frames), f"{stem}_%02d.jpg"], check=True
        )
    except subprocess.CalledProcessError:
        return None
    finally:
        mp4.unlink(missing_ok=True)
    return wav, sorted(stem.parent.glob(f"{stem.name}_*.jpg"))


def main(argv: list[str] | None = None) -> int:
    require_external_allowed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=6)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--max-ids", type=int, default=0, help="stop after this many identities")
    ap.add_argument("--hours", type=float, default=6.0, help="streaming time budget")
    ap.add_argument("--skip-features", action="store_true", help="stream only (CPU session)")
    ap.add_argument(
        "--from-output", default="", help="attached output of a streaming run: extract features only"
    )
    a = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    if a.from_output:
        return features_from_output(Path(a.from_output), out)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stream-unzip"], check=True)
    from stream_unzip import stream_unzip

    # selected frames + audio are kept in the job output so a feature-stage failure only costs a
    # re-extraction, not hours of streaming (private kernel output; VoxCeleb2 is CC-BY-4.0)
    media, tmp = out / "vox2dev_media", WORK / "tmp"
    media.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    t0 = time.time()
    per_id: dict[str, set] = {}
    jobs = []
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        for name, _size, chunks in stream_unzip(part_chunks(report)):
            name = name.decode("utf-8", "ignore")
            keep = False
            if name.endswith(".mp4"):
                p = Path(name)
                ident, video = p.parts[-3], p.parts[-2]
                vids = per_id.setdefault(ident, set())
                if video not in vids and len(vids) < a.videos:
                    if not (a.max_ids and ident not in per_id and len(per_id) >= a.max_ids):
                        keep = True
                        vids.add(video)
            if keep:
                mp4 = tmp / f"{ident}_{video}_{p.stem}.mp4"
                with open(mp4, "wb") as fh:
                    for c in chunks:
                        fh.write(c)
                stem = media / ident / f"{video}_{p.stem}"
                stem.parent.mkdir(parents=True, exist_ok=True)
                jobs.append((ident, video, p.stem, pool.submit(convert, mp4, stem, a.frames)))
            else:
                for _ in chunks:  # members must be consumed to advance the stream
                    pass
            if a.max_ids and len(per_id) > a.max_ids:
                break
            if time.time() - t0 > a.hours * 3600:
                report["stopped"] = "time budget"
                break
    except Exception as e:  # noqa: BLE001 - keep what was collected so far
        report["stream_error"] = f"{type(e).__name__}: {e}"
    report["stream_seconds"] = round(time.time() - t0)
    report["identities_seen"] = len(per_id)

    from speechbrain.inference.classifiers import EncoderClassifier

    lid = EncoderClassifier.from_hparams(source=LID, savedir=str(WORK / "lid"))
    rows, dropped, langs = [], 0, {}
    for ident, video, clip, fut in jobs:
        res = fut.result()
        if res is None:
            continue
        wav, jpgs = res
        lang = str(lid.classify_file(str(wav))[3][0])
        langs[lang] = langs.get(lang, 0) + 1
        if is_bengali(lang):
            dropped += 1
            continue
        for k, jpg in enumerate(jpgs):
            rows.append(
                {
                    "split": "ext_vox2dev",
                    "track": "train",
                    "lang": lang.split(":")[-1].strip() or "unknown",
                    "pair_id": f"vox2dev:{ident}:{video}:{clip}:{k}",
                    "row_in_list": len(rows),
                    "voice_path": wav.as_posix(),
                    "face_path": jpg.as_posix(),
                    "identity": f"vox2dev_{ident}",
                    "class_idx": -1,
                    "gender": None,
                }
            )
    pool.shutdown()
    df = pd.DataFrame(rows)
    digest = {p: sha1_file(Path(p)) for p in pd.concat([df.voice_path, df.face_path]).unique()}
    df["voice_sha1"], df["face_sha1"] = df.voice_path.map(digest), df.face_path.map(digest)
    (out / "data").mkdir(parents=True, exist_ok=True)
    ipath = out / "data" / "index_external.parquet"
    df[INDEX_COLUMNS].to_parquet(ipath, index=False)
    report.update(
        {
            "pairs": len(df),
            "identities": int(df.identity.nunique()),
            "clips": int(df.voice_sha1.nunique()),
            "dropped_bengali_clips": dropped,
            "gb_streamed": round(report.get("bytes", 0) / 2**30, 1),
            "top_languages": dict(sorted(langs.items(), key=lambda kv: -kv[1])[:15]),
        }
    )
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / "vox2_dev.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)

    shutil.rmtree(WORK, ignore_errors=True)
    if not a.skip_features:
        extract_features(ipath, out, report)
    return 0  # always succeed so the output (media, index) can be attached to a follow-up job


def features_from_output(src: Path, out: Path) -> int:
    """Re-point a streaming run's index at its attached media, then extract features."""
    df = pd.read_parquet(src / "data" / "index_external.parquet")
    for col in ("voice_path", "face_path"):
        tail = df[col].str.split("vox2dev_media/", n=1).str[1]
        df[col] = (src / "vox2dev_media").as_posix() + "/" + tail
    (out / "data").mkdir(parents=True, exist_ok=True)
    ipath = out / "data" / "index_external.parquet"
    df.to_parquet(ipath, index=False)
    report = json.loads((src / "reports" / "vox2_dev.json").read_text())
    (out / "reports").mkdir(parents=True, exist_ok=True)
    extract_features(ipath, out, report)
    return 0


def extract_features(ipath: Path, out: Path, report: dict) -> None:
    import traceback

    from flag.jobs import extract_faces, extract_voices, vggface

    steps = [
        ("vggface", lambda: vggface.main(["--index", str(ipath), "--parity", "0", SKIP_POOL5])),
        ("faces", lambda: extract_faces.main(["--index", str(ipath), "--encoders", ""])),
        (
            "voices",
            lambda: extract_voices.main(["--index", str(ipath), "--encoders", "wespeaker_r293"]),
        ),
    ]
    for name, fn in steps:
        try:
            fn()
            report.setdefault("features_done", []).append(name)
        except Exception:  # noqa: BLE001 - recorded, media stays for a re-run
            report.setdefault("feature_errors", {})[name] = traceback.format_exc(limit=6)
    shutil.rmtree(out / "features" / "face_aligned", ignore_errors=True)
    (out / "reports" / "vox2_dev.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
