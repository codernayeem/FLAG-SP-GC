"""Kaggle job: VAD + windowing once per unique wav, then the voice encoders.

    python -m flag.jobs.extract_voices --encoders wespeaker_r293,wespeaker_r34,ecapa_sb,wavlm_sv

Writes $FLAG_OUT/features/<encoder>/ (clip embeddings, plus windows.npy + windows.parquet with the
per-window embeddings) and $FLAG_OUT/reports/voices.json (VAD stats, timings, errors).
Resumable: clip embeddings are written in parts; parts found under $FLAG_RESUME are reused.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from flag.config import get_paths
from flag.data.index import build_index
from flag.features import cache
from flag.features.voice import (
    HOP_S,
    MIN_SPEECH_S,
    WHOLE_MAX_S,
    WIN_S,
    EcapaSpeechBrain,
    Vad,
    WavLMSV,
    WeSpeakerOnnx,
    degrade,
    load_wav,
    windows,
)
from flag.ledger import git_sha

PART = 500
PREPROC = (
    f"16 kHz mono; Silero VAD (fallback to full clip if < {MIN_SPEECH_S} s speech); "
    f"clips <= {WHOLE_MAX_S} s whole, else {WIN_S} s windows / {HOP_S} s hop, mean of L2-normed windows"
)


def build_encoders(names: list[str]) -> dict:
    encs = {}
    for n in names:
        if n.startswith("wespeaker"):
            encs[n] = WeSpeakerOnnx(n)
        elif n == "ecapa_sb":
            encs[n] = EcapaSpeechBrain()
        elif n == "wavlm_sv":
            encs[n] = WavLMSV()
        else:
            raise ValueError(n)
    return encs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="wespeaker_r293,wespeaker_r34,ecapa_sb,wavlm_sv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--degrade",
        action="store_true",
        help="validation protocol v2: embed degraded copies of TRAIN voices into <encoder>__shift",
    )
    ap.add_argument(
        "--index", default="", help="index parquet (e.g. external data); default: v4 lists"
    )
    args = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    feat_root = out / "features"
    resume = os.environ.get("FLAG_RESUME")
    report: dict = {"timings_s": {}, "errors": {}}

    paths = get_paths()
    index = pd.read_parquet(args.index) if args.index else build_index(paths)
    if args.degrade:
        index = index[index.split == "train"]
    uniq = index.drop_duplicates("voice_sha1")[["voice_sha1", "voice_path"]].reset_index(drop=True)
    if args.limit:
        uniq = uniq.iloc[: args.limit]
    report["unique_voices"] = len(uniq)
    path_of = dict(zip(uniq.voice_sha1, uniq.voice_path, strict=True))

    names = [e for e in args.encoders.split(",") if e]
    t = time.time()
    try:
        encs = build_encoders(names)
    except Exception as e:  # noqa: BLE001
        report["errors"]["load"] = f"{type(e).__name__}: {e}"
        (out / "reports").mkdir(parents=True, exist_ok=True)
        (out / "reports" / "voices.json").write_text(json.dumps(report, indent=1))
        raise
    report["timings_s"]["load_models"] = time.time() - t
    base_outputs = [n for n in names] + (["ecapa_sb_pool"] if "ecapa_sb" in names else [])
    suffix = "__shift" if args.degrade else ""
    outputs = [n + suffix for n in base_outputs]
    writers = {n: cache.PartWriter(n, feat_root) for n in outputs}
    if resume:
        for n in outputs:
            src = Path(resume) / "features" / n / "parts"
            if src.exists():
                shutil.copytree(src, writers[n].dir, dirs_exist_ok=True)
    done = set.intersection(*(w.done() for w in writers.values())) if writers else set()
    todo = uniq[~uniq.voice_sha1.isin(done)].reset_index(drop=True)
    report["resumed"] = len(uniq) - len(todo)

    vad = Vad()
    buf = {n: ([], [], []) for n in outputs}  # sha1s, clip embs, window embs
    stats = []
    t = time.time()
    for i, row in todo.iterrows():
        y, info = load_wav(str(paths.data_root / row.voice_path))
        if args.degrade:
            y, info["shift"] = degrade(y, row.voice_sha1)
        speech, kept = vad(y)
        segs = windows(speech)
        stats.append(
            {
                "sha1": row.voice_sha1,
                "dur": len(y) / 16000,
                "speech": kept,
                "n_win": len(segs),
                **info,
            }
        )
        for n, enc in encs.items():
            res = enc(segs)
            pairs = (
                [(n, res)] if n != "ecapa_sb" else [("ecapa_sb", res[0]), ("ecapa_sb_pool", res[1])]
            )
            for key, ce in [(k + suffix, c) for k, c in pairs]:
                buf[key][0].append(row.voice_sha1)
                buf[key][1].append(ce.clip)
                buf[key][2].append(ce.windows)
        if (i + 1) % PART == 0 or i == len(todo) - 1:
            for n, (s, c, w) in buf.items():
                if s:
                    extras = pd.DataFrame({"n_win": [len(x) for x in w]})
                    writers[n].add(s, np.stack(c), extras)
                    np.save(
                        writers[n].dir
                        / f"win_{len(list(writers[n].dir.glob('win_*.npy'))):05d}.npy",
                        np.concatenate(w).astype(np.float16),
                    )
            buf = {n: ([], [], []) for n in outputs}
            print(f"[voices] {i + 1}/{len(todo)} in {time.time() - t:.0f} s", flush=True)
    report["timings_s"]["embed_all"] = time.time() - t

    st = pd.DataFrame(stats)
    if len(st):
        report["vad"] = {
            "median_speech_fraction": float((st.speech / st.dur).median()),
            "fallback_full_clip": int((st.speech < MIN_SPEECH_S).sum()),
            "resampled": int(st.resampled.sum()),
            "multichannel": int((st.channels > 1).sum()),
            "windows_mean": float(st.n_win.mean()),
        }
    for n in outputs:
        wins = sorted(writers[n].dir.glob("win_*.npy"))
        win_arr = np.concatenate([np.load(p) for p in wins]) if wins else None
        for p in wins:
            p.unlink()
        meta = {"git_sha": git_sha(), "preprocessing": PREPROC}
        base = n.removesuffix(suffix) if suffix else n
        if suffix:
            meta["shift"] = (
                "validation protocol v2: telephone/codec/noise/reverb, 1-2 per file, seeded by sha1"
            )
        if base in encs:
            meta.update(encs[base].meta)
        elif base == "ecapa_sb_pool":
            meta.update(
                {**encs["ecapa_sb"].meta, "layer": "asp_bn output (pooled statistics, 6144-d)"}
            )
        d = cache.finalize(n, feat_root, path_of, meta)
        if win_arr is not None:
            idx = pd.read_parquet(d / "index.parquet")
            np.save(d / "windows.npy", win_arr)
            # window rows follow part order, which equals index order before finalize dedup
            owner = (
                np.repeat(idx.sha1.to_numpy(), idx.n_win.to_numpy())
                if len(win_arr) == idx.n_win.sum()
                else None
            )
            if owner is not None:
                pd.DataFrame({"sha1": owner}).to_parquet(d / "windows.parquet", index=False)
            else:
                report["errors"][
                    f"{n}_windows"
                ] = "window count mismatch; windows.parquet not written"
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "voices.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
