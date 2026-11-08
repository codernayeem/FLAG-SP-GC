"""Score FLAG-style list folders (the eval lists of 11 Nov, other test sets, dev dry runs) with a frozen system.

python -m tv2.evallists register NAME ROOT        # ROOT/<track>/<Lang>_test.txt, lines '<pair_id> <voice> <face>'
python -m tv2.evallists extract NAME [--system S] # tailor_v0 passes for feature source lists_NAME (GPU, resumable);
                                                  # --system S: also the mirrored faces a face_flip system needs
python -m tv2.evallists score NAME SYSTEM --out subs/x.zip [--compare ref.zip]

Every file is embedded on its own by the pinned pretrained encoders, and every pair is scored on its own by the
frozen system (training-only statistics): nothing is fitted, normalised or selected on the lists (no Tier A or B).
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
from tv1 import data as D
from tv1 import estimate as E

# vgen3 (2026-10-13): VoxBlink2 WeSpeaker encoders, needed by p021/p022 (vb2_samr100ft)
# fgen3 (2026-10-27): PE-Core L / DFN5B / MetaCLIP2 face encoders, needed by p025 (pe_core_l14)
# fgen4 (2026-10-30): PE-Core G face encoder, needed by p026 (pe_core_g14)
# fgen5 (2026-11-03): MetaCLIP2-G face encoder, needed by cand_fam12_pemg_s6 (metaclip2_g14)
PASSES = ["voice", "vattr", "face", "fattr", "fgen", "fgen2", "vgen", "vgen3", "fgen3", "fgen4", "fgen5"]
FINALIZE = ["finalize", "finalize_fgen", "finalize_fgen2", "finalize_vgen", "finalize_vgen3", "finalize_fgen3", "finalize_fgen4",
            "finalize_fgen5"]
REGISTRY = D.REPO / "tailor_data" / "work" / "list_sources.json"


def source_of(name: str) -> str:
    return f"lists_{name}"


def register(name: str, root: str) -> None:
    from tailor.sources import list_files

    rootp = Path(root).resolve()
    found = list_files(rootp)
    if not found:
        raise FileNotFoundError(f"no <track>/<list>.txt under {rootp}")
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
    if reg.get(source_of(name), str(rootp)) != str(rootp):
        raise ValueError(f"{name} is registered to {reg[source_of(name)]}")
    reg[source_of(name)] = str(rootp)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=1))
    for track, lst, f in found:
        print(f"{track}/{lst}: {sum(1 for x in f.read_text().split(chr(10)) if x.strip())} pairs")


def pairs(name: str) -> pd.DataFrame:
    """pair_id, track, lang, row_in_list, face_sha1, voice_sha1 (lang = list name before '_', as the dev lists)."""
    import hashlib
    from functools import cache

    from tailor.sources import list_files, list_root

    @cache
    def sha(path: str) -> str:  # by content: lists may hold copies of one file under several paths
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()

    rows = []
    for track, lst, f in list_files(list_root(source_of(name))):
        for i, line in enumerate(x for x in f.read_text().split("\n") if x.strip()):
            pid, voice, face = line.split()
            rows.append((pid, track, lst.split("_")[0], i, sha(str(f.parent / face)), sha(str(f.parent / voice))))
    df = pd.DataFrame(rows, columns=["pair_id", "track", "lang", "row_in_list", "face_sha1", "voice_sha1"])
    if df.duplicated(["track", "lang", "pair_id"]).any():
        raise ValueError("duplicate pair_id inside a list")
    return df


def extract(name: str, workers: int = 6, system: str | None = None) -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(["tailor_v0", "src", os.environ.get("PYTHONPATH", "")])}
    for p in PASSES + FINALIZE:
        cmd = [sys.executable, "-m", "tailor.extract", source_of(name), "--pass", p]
        if p in PASSES:
            cmd += ["--workers", str(workers)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=D.REPO, env=env)
    if system and json.loads((D.REPO / "tailor_data" / "systems" / system / "system.json").read_text()).get("face_flip"):
        # tailor_v11 step 0: flipped face embeddings (tv2.flip), then a completeness check
        for c in ("extract", "check"):
            cmd = [sys.executable, "-m", "tv2.flip", c, source_of(name), "--system", system]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=D.REPO, env={**env, "PYTHONPATH": os.pathsep.join(
                ["tailor_v1", "tailor_v2", env["PYTHONPATH"]])})


def compare(a: Path, b: Path) -> float:
    """Max |score difference| between two submission zips with the same files and pair order."""
    za, zb = zipfile.ZipFile(a), zipfile.ZipFile(b)
    assert sorted(za.namelist()) == sorted(zb.namelist()), "different files"
    worst = 0.0
    for n in za.namelist():
        if n.endswith("/"):
            continue
        x = [ln.split() for ln in za.read(n).decode().split("\n") if ln.strip()]
        y = [ln.split() for ln in zb.read(n).decode().split("\n") if ln.strip()]
        assert [r[0] for r in x] == [r[0] for r in y], f"{n}: pair order differs"
        worst = max(worst, max(abs(float(r[1]) - float(s[1])) for r, s in zip(x, y, strict=True)))
    return worst


def score(name: str, system: str, out: str, ref: str | None = None) -> None:
    from tv2.system import score as sys_score

    p = pairs(name)
    res = sys_score(system, p, source=source_of(name))
    zp = E.write_dev_zip(res.sim, p, D.REPO / out)
    print(f"wrote {zp} ({len(p)} pairs, {p.groupby(['track', 'lang']).size().to_dict()})")
    if ref:
        print(f"max |diff| vs {ref}: {compare(zp, D.REPO / ref):.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("register")
    r.add_argument("name")
    r.add_argument("root")
    x = sp.add_parser("extract")
    x.add_argument("name")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--system", help="frozen system to prepare for (adds the flip pass for face_flip systems)")
    s = sp.add_parser("score")
    s.add_argument("name")
    s.add_argument("system")
    s.add_argument("--out", required=True)
    s.add_argument("--compare")
    a = ap.parse_args()
    if a.cmd == "register":
        register(a.name, a.root)
    elif a.cmd == "extract":
        extract(a.name, a.workers, a.system)
    else:
        score(a.name, a.system, a.out, a.compare)


if __name__ == "__main__":
    main()
