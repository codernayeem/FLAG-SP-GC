"""Run every source to completion, in order, as its raw archives become available.

    python -m tailor.run_all [--sources challenge train_shift ...] [--workers 10]

For each source: wait until its downloads carry a .ok marker, run the voice and face passes as two
concurrent processes (face and voice models never share a process; see tailor.extract), finalize,
run the same-modality sanity check, and append a summary to reports/run_all.jsonl. Everything is
resumable: rerunning skips finished parts and finished sources.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from tailor import paths, sources

NEEDS = {
    "challenge": ["challenge/train_set.zip", "challenge/dev_set.zip"],
    "train_shift": ["challenge/train_set.zip"],
    "nym_aug_faces": ["nym_aug/augmented_faces.zip"],
    "nym_aug_voices": ["nym_aug/augmented_voices.zip"],
    "mavv1": ["mavceleb/mavceleb_v1_train.zip"],
    "mavv2": ["mavceleb/mavceleb_v2_complete.zip"],
    "mavv3": ["mavceleb/mavceleb_v3_tran.zip"],
    "vox1test": [],  # YouTube-fetched incrementally (tailor.youtube); rerun later for new items
    "voxblink2": [],
    "vox2test": ["vox2/vox2_test_mp4.zip"],
    **{f"vox2dev_{k}": [f"vox2/vox2_mp4_{k}.zip"] for k in range(1, 7)},
}
RETRY_FAILED_S = 1800
ORDER = ["challenge", "train_shift", "nym_aug_faces", "nym_aug_voices", "mavv3", "mavv1", "mavv2", "vox2test",
         "vox1test", "voxblink2", *[f"vox2dev_{k}" for k in range(1, 7)]]


def ready(source: str) -> bool:
    return all((paths.raw() / f"{r}.ok").exists() for r in NEEDS[source])


def finished(source: str) -> bool:
    rep = paths.features(source) / "extract_report.json"
    if not rep.exists():
        return False
    r = json.loads(rep.read_text())
    if not r.get("complete", False):
        return False
    if source in ("vox1test", "voxblink2"):
        return False  # keep revisiting: new YouTube fetches grow the manifest
    return True


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(paths.logs() / "run_all.log", "a") as fh:
        fh.write(line + "\n")


def run_source(source: str, workers: int, inflight: int, only: str | None = None) -> dict | None:
    man = sources.build(source)
    mods = set(man.modality)
    passes = [w for w, m in (("voice", {"voice", "av"}), ("vattr", {"voice", "av"}), ("face", {"face", "av"}),
                             ("fattr", {"face", "av"})) if mods & m]
    if only:
        passes = [w for w in passes if w == only]
    base = [sys.executable, "-m", "tailor.extract", source, "--workers", str(workers), "--inflight", str(inflight)]
    t0 = time.time()
    # sequential: run concurrently, the face pass's ONNX Runtime arena ran out of GPU memory
    # next to the voice pass (mavv3, 2026-09-30); concurrency only gained ~20%
    rcs = {}
    for w in passes:
        rcs[w] = subprocess.run([*base, "--pass", w], stdout=open(paths.logs() / f"{source}_{w}.out", "a"),
                                stderr=subprocess.STDOUT).returncode
        if rcs[w]:
            break
    if any(rcs.values()):
        raise RuntimeError(f"{source}: pass exit codes {rcs}")
    if only:
        return None  # a single pass: no finalize
    rc = subprocess.run([*base, "--pass", "finalize"], stdout=open(paths.logs() / f"{source}_finalize.out", "a"),
                        stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"{source}: finalize exit code {rc}")
    from tailor.verify import sanity

    rep_path = paths.features(source) / "extract_report.json"
    rep = json.loads(rep_path.read_text())
    try:
        rep["sanity_eer"] = sanity(source)
    except Exception as e:  # noqa: BLE001 - sanity is informative only
        rep["sanity_eer"] = f"{type(e).__name__}: {e}"
    grew = rep.get("face_items", 0) + rep.get("voice_items", 0) > 0
    rep["complete"] = grew  # an empty result (e.g. voxblink2 before its metadata download finishes)
    # is retried, not marked done, so growing YouTube-fetched sources get picked up automatically
    rep["hours"] = round((time.time() - t0) / 3600, 2)
    rep_path.write_text(json.dumps(rep, indent=1, default=str))
    with open(paths.reports() / "run_all.jsonl", "a") as fh:
        fh.write(json.dumps(rep, default=str) + "\n")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=ORDER)
    ap.add_argument("--workers", type=int, default=6, help="CPU workers per pass (two passes run at once)")
    ap.add_argument("--inflight", type=int, default=384, help="decoded items waiting for the GPU, per pass")
    ap.add_argument("--only-pass", choices=["voice", "face", "vattr", "fattr"], help="run just this pass for every source (no finalize)")
    a = ap.parse_args(argv)
    todo = [s for s in a.sources if not finished(s)]
    log(f"run_all start: {todo}")
    failed_at: dict[str, float] = {}
    while todo:
        now = time.time()
        src = next((s for s in todo if ready(s) and now - failed_at.get(s, 0) > RETRY_FAILED_S), None)
        if src is None:
            time.sleep(60)
            continue
        log(f"{src}: start")
        try:
            rep = run_source(src, a.workers, a.inflight, a.only_pass)
        except Exception as e:  # noqa: BLE001 - one broken source must not stop the others
            log(f"{src}: FAILED ({type(e).__name__}: {e}); retry in {RETRY_FAILED_S // 60} min")
            failed_at[src] = time.time()
            continue
        if rep is None:
            log(f"{src}: {a.only_pass} pass done")
        else:
            log(f"{src}: done in {rep['hours']} h; " + json.dumps({k: v for k, v in rep.items() if k.endswith(("_items", "dropped", "errors"))}))
        todo.remove(src)
    log("run_all: all sources complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
