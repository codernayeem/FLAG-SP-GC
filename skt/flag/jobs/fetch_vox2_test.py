"""Kaggle GPU job: VoxCeleb2 test (118 identities) -> frames + 16 kHz audio -> index -> features.

Source: https://huggingface.co/datasets/ProgramComputer/voxceleb, vox2/vox2_test_mp4.zip (8.3 GB,
CC-BY-4.0). Gated by config.ALLOW_EXTERNAL_DATA (user decision 2026-09-26: "go aggressively").
Everything raw stays in /tmp (never exported). Per identity at most --max-videos videos and
--clips-per-video clips; per clip --frames frames (1 per second) paired with the clip audio, like
MAV-Celeb. Clips that VoxLingua107 LID labels Bengali are dropped so Bengali stays unheard.
Then: VGG-Face fc7/pool5 (torch port), insightface detection + gender/age, WeSpeaker r293.

    python -m flag.jobs.fetch_vox2_test [--max-videos 12] [--clips-per-video 2] [--frames 3]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

from flag.data.external import require_external_allowed
from flag.data.index import INDEX_COLUMNS, sha1_file

HF_REPO = "ProgramComputer/voxceleb"
HF_FILE = "vox2/vox2_test_mp4.zip"
LID = "speechbrain/lang-id-voxlingua107-ecapa"
WORK = Path("/tmp/vox2test")


def is_bengali(label: str) -> bool:
    return str(label).split(":")[0].strip().lower() in {"bn", "bengali"}


def main(argv: list[str] | None = None) -> int:
    require_external_allowed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-videos", type=int, default=12)
    ap.add_argument("--clips-per-video", type=int, default=2)
    ap.add_argument("--frames", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    media = WORK / "media"
    tmp = WORK / "tmp"
    media.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(exist_ok=True)
    report: dict = {}

    from huggingface_hub import hf_hub_download
    from speechbrain.inference.classifiers import EncoderClassifier

    zpath = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=str(WORK / "dl"))
    lid = EncoderClassifier.from_hparams(source=LID, savedir=str(WORK / "lid"))
    rows, dropped, langs = [], 0, {}
    per_id: dict[str, dict[str, int]] = {}
    with zipfile.ZipFile(zpath) as zf:
        members = sorted(n for n in zf.namelist() if n.endswith(".mp4"))
        report["mp4_in_zip"] = len(members)
        for m in members:
            parts = Path(m).parts  # .../idXXXXX/<video>/<clip>.mp4
            ident, video = parts[-3], parts[-2]
            vids = per_id.setdefault(ident, {})
            if video not in vids and len(vids) >= a.max_videos:
                continue
            if vids.get(video, 0) >= a.clips_per_video:
                continue
            vids[video] = vids.get(video, 0) + 1
            mp4 = Path(zf.extract(m, tmp))
            stem = media / ident / f"{video}_{Path(m).stem}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            wav = stem.with_suffix(".wav")
            q = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4)]
            subprocess.run([*q, "-ac", "1", "-ar", "16000", str(wav)], check=True)
            lang = str(lid.classify_file(str(wav))[3][0])
            langs[lang] = langs.get(lang, 0) + 1
            if is_bengali(lang):
                dropped += 1
                wav.unlink()
                mp4.unlink()
                continue
            subprocess.run(
                [*q, "-vf", "fps=1", "-frames:v", str(a.frames), f"{stem}_%02d.jpg"], check=True
            )
            mp4.unlink()
            for k, jpg in enumerate(sorted(stem.parent.glob(f"{stem.name}_*.jpg"))):
                rows.append(
                    {
                        "split": "ext_vox2test",
                        "track": "train",
                        "lang": lang.split(":")[-1].strip() or "unknown",
                        "pair_id": f"vox2test:{ident}:{video}:{Path(m).stem}:{k}",
                        "row_in_list": len(rows),
                        "voice_path": wav.as_posix(),
                        "face_path": jpg.as_posix(),
                        "identity": f"vox2test_{ident}",
                        "class_idx": -1,
                        "gender": None,
                    }
                )
    Path(zpath).unlink(missing_ok=True)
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
            "top_languages": dict(sorted(langs.items(), key=lambda kv: -kv[1])[:15]),
        }
    )
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / "vox2_test.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)

    from flag.jobs import extract_faces, extract_voices, vggface

    try:
        vggface.main(["--index", str(ipath), "--parity", "0"])
        extract_faces.main(["--index", str(ipath), "--encoders", ""])
        extract_voices.main(["--index", str(ipath), "--encoders", "wespeaker_r293"])
    finally:
        shutil.rmtree(WORK, ignore_errors=True)  # raw media is never exported
        shutil.rmtree(out / "features" / "face_aligned", ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
