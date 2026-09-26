"""Kaggle job (P05 stage B): VoxCeleb2 test (118 identities) -> frames, 16 kHz wavs, index.

Gated by config.ALLOW_EXTERNAL_DATA. Source: https://huggingface.co/datasets/ProgramComputer/voxceleb
(vox2_test_mp4.zip, CC-BY-4.0). Disk: the zip is ~8.9 GB, so members are streamed one video at a
time: extract to tmp, take 1 frame per second (like MAV-Celeb) and the 16 kHz mono audio, delete.
Language filter: speechbrain VoxLingua107 ECAPA spoken-language ID; clips detected as Bengali are
dropped so Bengali stays unheard. Counts go to reports/vox2_test.json.

    python -m flag.jobs.fetch_vox2_test [--max-videos-per-id 20] [--frames-per-video 3]
"""

from __future__ import annotations

import argparse
import json
import os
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
BENGALI = {"bn", "bn: Bengali", "Bengali"}


def main(argv: list[str] | None = None) -> int:
    require_external_allowed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-videos-per-id", type=int, default=20)
    ap.add_argument("--frames-per-video", type=int, default=3)
    args = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    root, tmp = out / "vox2_test", out / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(exist_ok=True)

    from huggingface_hub import hf_hub_download
    from speechbrain.inference.classifiers import EncoderClassifier

    zpath = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=str(out / "dl"))
    lid = EncoderClassifier.from_hparams(source=LID, savedir=str(out / "lid"))
    rows, dropped, per_id = [], 0, {}
    with zipfile.ZipFile(zpath) as zf:
        for m in [n for n in zf.namelist() if n.endswith(".mp4")]:
            parts = Path(m).parts  # .../idXXXXX/<video>/<clip>.mp4
            ident, video = parts[-3], parts[-2]
            if (
                per_id.get(ident, set())
                and len(per_id[ident]) >= args.max_videos_per_id
                and video not in per_id[ident]
            ):
                continue
            per_id.setdefault(ident, set()).add(video)
            mp4 = Path(zf.extract(m, tmp))
            stem = root / ident / f"{video}_{Path(m).stem}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            wav = stem.with_suffix(".wav")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(mp4),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav),
                ],
                check=True,
            )
            lang = lid.classify_file(str(wav))[3][0]
            if lang in BENGALI or str(lang).startswith("bn"):
                dropped += 1
                wav.unlink()
                mp4.unlink()
                continue
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(mp4),
                    "-vf",
                    "fps=1",
                    "-frames:v",
                    str(args.frames_per_video),
                    f"{stem}_%02d.jpg",
                ],
                check=True,
            )
            mp4.unlink()
            for k, jpg in enumerate(sorted(stem.parent.glob(f"{stem.name}_*.jpg"))):
                rows.append(
                    {
                        "split": "ext_vox2test",
                        "track": "train",
                        "lang": str(lang),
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
    (out / "data").mkdir(exist_ok=True)
    df[INDEX_COLUMNS].to_parquet(out / "data" / "index_external.parquet", index=False)
    report = {
        "pairs": len(df),
        "identities": df.identity.nunique(),
        "dropped_bengali_clips": dropped,
        "languages": df.drop_duplicates("voice_sha1").lang.value_counts().head(20).to_dict(),
    }
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / "vox2_test.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
