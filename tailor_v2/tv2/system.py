"""Frozen submission systems: everything needed to score any (face, voice) list again without retraining.

python -m tv2.system freeze NAME --ng run1,run2 --g run1,run2 [--snapshot voxblink2:voice=8764,face=8777] [--note ...]
python -m tv2.system freeze ... --score-override "{age_agree: {langs: [English]}}"   # system-level scoring rule (p022)
python -m tv2.system freeze ... --face-flip      # face flip averaging at scoring time (p031; tv2.flip)
python -m tv2.system verify NAME [--zip subs/x.zip]     # rescore dev from the frozen files; must match exactly
python -m tv2.system score NAME --source SRC --pairs pairs.parquet --out sims.parquet

A system lives in tailor_data/systems/NAME/:
  system.json                    members per track (equal weights), per member: run dir, config, seeds, sha256 of files
  members/<run>/seed<k>.pt       the trained head (state, cfg, seed, id_index), copied from the run dir
  members/<run>/seed<k>_stats.npz scoring statistics frozen at freeze time from TRAINING rows only:
                                 gender directions (degender), voice->face age calibration (age_agree)
Scoring a list needs only these files, the pretrained encoders' features of the list's files (tailor_v0 extraction
into feature source SRC: passes voice, vattr, face, fattr, fgen, fgen2, vgen) and the attribute caches of SRC. The
training banks are NOT needed at scoring time. A `face_flip` system (system.json "face_flip": true, tailor_v11 step 0)
also needs the flipped face embeddings of SRC (`python -m tv2.flip extract SRC --system NAME`, GPU): every face
encoder block becomes L2(L2(e(x)) + L2(e(flip x))) (arcface_r100 is flip-averaged in its cache); the checkpoints and
the training-row statistics are those of the unflipped system.

Why the snapshot: the scorer's training statistics are computed from rows_table, which grows with the VoxBlink2 fetch.
`--snapshot` limits a source to its first N rows (rows are appended, verified for voxblink2 on 2026-10-08), i.e. the
rows the system was trained and scored with.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tv1 import data as D
from tv1 import score as S
from tv1 import split as SP
from tv1.model import Center, Model
from tv1.train import DEV, project
from tv2.family import run_dir

SYSTEMS = D.REPO / "tailor_data" / "systems"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@contextlib.contextmanager
def snapshot(limits: dict[str, dict[str, int]] | None):
    """Temporarily cut rows_table(modality) to the first N rows of a source: {source: {modality: N}}."""
    if not limits:
        yield
        return
    orig = D.rows_table

    def cut(modality: str) -> pd.DataFrame:
        rt = orig(modality)
        drop = np.zeros(len(rt), bool)
        for src, lim in limits.items():
            if modality in lim:
                idx = np.flatnonzero(rt.source.to_numpy() == src)
                if lim[modality] > len(idx):
                    # 2026-10-25: a limit above the rows present silently grows when the fetch appends a round
                    raise ValueError(f"rows_snapshot {src}/{modality}={lim[modality]} > {len(idx)} rows present: "
                                     "use the de-duplicated row counts of tailor_v4/snapshot.py")
                drop[idx[lim[modality]:]] = True
        return rt[~drop].reset_index(drop=True)

    D.rows_table = cut
    try:
        yield
    finally:
        D.rows_table = orig


def in_dims(cfg: dict) -> tuple[int, int]:
    one = D.dev_pairs().iloc[:1]
    return (D.dev_features("face", tuple(cfg["face"]), one.face_sha1.to_numpy()).shape[1],
            D.dev_features("voice", tuple(cfg["voice"]), one.voice_sha1.to_numpy()).shape[1])


def blocks(encoders: list[str]) -> list[tuple[int, int]]:
    emb = [e for e in encoders if e not in D.ATTR]
    dims = [D.cache_emb("challenge", e).shape[1] for e in emb]
    st = np.concatenate([[0], np.cumsum(dims)])
    return [(int(st[i]), int(st[i + 1])) for i in range(len(emb))]


def load_model(ckpt: dict) -> Model:
    cfg, state = ckpt["cfg"], ckpt["state"]
    centers = (None, None)
    if cfg["model"].get("center", True):
        nap = {"face": 0, "voice": int((cfg["model"].get("nap") or {}).get("k", 0))}  # tailor_v5 voice NAP buffers
        centers = tuple(Center(blocks(cfg[m]), [torch.zeros(b - a) for a, b in blocks(cfg[m])], nap[m])
                        for m in ("face", "voice"))
    fd, vd = in_dims(cfg)
    model = Model(fd, vd, len(ckpt["id_index"]), {**cfg["model"], "w_cls": 0.0}, centers)
    model.load_state_dict(state)
    return model.to(DEV).eval()


def frozen_scorer(cfg: dict, stats: dict) -> S.Scorer:
    sc = S.Scorer.__new__(S.Scorer)
    sc.cfg = cfg.get("score", {}) or {}
    if not S.ALLOW_LEGACY_SCORING and ("asnorm" in sc.cfg or (sc.cfg.get("age_agree") or {}).get("langs")):
        raise ValueError("this system uses forbidden scoring (cohort AS-norm or a list-language switch, USER DECISION "
                         "2026-10-25); TV_LEGACY_SCORING=1 only to reproduce it, never to submit it")
    sc.fbank = sc.vbank = None  # only used by Scorer.cv (local CV), never by Scorer.dev
    sc.cohort = stats.get("cohort")
    sc.calib = tuple(stats["calib"]) if "calib" in stats else None
    sc.age_model = {k: stats[k] for k in ("age_w", "age_mu", "age_b")} if "age_w" in stats else None
    if (sc.cfg.get("age_agree") or {}).get("conf"):  # tailor_v10 step 5: confidence-weighted age cue
        sc.calib24 = tuple(stats["calib24"])
        sc.conf_model = {k: stats[f"conf_{k}"] for k in ("age_w", "age_mu", "age_b")}
    sc.degender = set(sc.cfg.get("degender", []))
    if sc.degender:
        sc.dirs = {"face": stats["dir_face"], "voice": stats["dir_voice"]}
    return sc


def with_override(cfg: dict, override: dict | None) -> dict:
    """cfg with system-level scoring overrides merged into cfg["score"] (one level deep: {age_agree: {langs: [...]}})."""
    if not override:
        return cfg
    sc = dict(cfg.get("score", {}) or {})
    for k, v in override.items():
        sc[k] = {**(sc.get(k) or {}), **v} if isinstance(v, dict) else v
    return {**cfg, "score": sc}


def freeze(name: str, ng: list[str], g: list[str], limits: dict | None, note: str = "",
           score_override: dict | None = None, face_flip: bool = False) -> Path:
    out = SYSTEMS / name
    if out.exists():
        raise FileExistsError(f"{out} exists; systems are write-once")
    (out / "members").mkdir(parents=True)
    members = {}
    with snapshot(limits):
        for run in dict.fromkeys(ng + g):
            rd = run_dir(run)
            if not sorted((rd / "models").glob("seed*.pt")):  # e.g. a tv2.rescore copy: freeze its source run instead
                raise FileNotFoundError(f"{run}: no checkpoints in {rd / 'models'}")
            cfg = with_override(yaml.safe_load((rd / "config.yaml").read_text()), score_override)
            held = SP.holdout_ids(cfg.get("split_seed", 0))  # tv2.run scores every model with the CV holdout excluded
            fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
            md = out / "members" / run
            md.mkdir()
            files = {}
            for ck in sorted((rd / "models").glob("seed*.pt")):
                shutil.copy2(ck, md / ck.name)
                ckpt = torch.load(md / ck.name, map_location="cpu", weights_only=False)
                model = load_model(ckpt)
                sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(ckpt["id_index"]), held)
                st = {}
                if sc.cohort is not None:
                    st["cohort"] = sc.cohort
                if sc.calib is not None:
                    st["calib"] = np.array(sc.calib)
                if getattr(sc, "age_model", None) is not None:
                    st.update(sc.age_model)
                if getattr(sc, "conf_model", None) is not None:
                    st["calib24"] = np.array(sc.calib24)
                    st.update({f"conf_{k}": v for k, v in sc.conf_model.items()})
                if sc.degender:
                    st["dir_face"], st["dir_voice"] = sc.dirs["face"], sc.dirs["voice"]
                np.savez(md / f"{ck.stem}_stats.npz", **st)
                files[ck.name] = sha256(md / ck.name)
                files[f"{ck.stem}_stats.npz"] = sha256(md / f"{ck.stem}_stats.npz")
            (md / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            members[run] = {"run_dir": str(rd.relative_to(D.REPO)), "face": cfg["face"], "voice": cfg["voice"],
                            "score": cfg.get("score", {}), "holdout": cfg.get("holdout", True), "files": files}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=D.REPO).stdout.strip()
    meta = {"name": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": git,
            "tracks": {"no_gender": ng, "gender": g}, "weights": "equal (mean of member similarities per track)",
            "member_similarity": "mean over the member's seeds of tv1.score.Scorer.dev with frozen stats",
            "snapshot": limits or {}, "score_override": score_override or {}, "face_flip": bool(face_flip),
            "note": note, "members": members}
    (out / "system.json").write_text(json.dumps(meta, indent=1))
    return out


def score(name: str, pairs: pd.DataFrame, source: str = "challenge") -> pd.DataFrame:
    """pairs: face_sha1, voice_sha1, track (no_gender | gender). Returns per-member and final similarities."""
    root = SYSTEMS / name
    meta = json.loads((root / "system.json").read_text())
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    flip = bool(meta.get("face_flip"))
    if flip:
        from tv2 import flip as FL

        miss = FL.missing(source, FL.system_encoders(name), fu)
        if miss:
            raise FileNotFoundError(f"{name} uses face flip averaging; flipped embeddings missing in {source}: {miss} "
                                    f"(python -m tv2.flip extract {source} --system {name})")
    member_sim = {}
    for run, m in meta["members"].items():
        md = root / "members" / run
        feats = FL.tta_features if flip else D.features
        fx = feats(source, list(m["face"]), fu).astype(np.float32)
        vx = D.features(source, list(m["voice"]), vu).astype(np.float32)
        sims = []
        for ck in sorted(md.glob("seed*.pt")):
            ckpt = torch.load(ck, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            stats = dict(np.load(md / f"{ck.stem}_stats.npz"))
            # the member's frozen score config (system.json, = its config.yaml), not the checkpoint's training config:
            # a system may rescore a run with other cues (p024: p023's models without the language switch)
            sc = frozen_scorer(with_override({"score": m["score"]}, meta.get("score_override")), stats)
            s = sc.dev(pairs, pd.Index(fu), project(model.face, fx), pd.Index(vu), project(model.voice, vx), source=source)
            sims.append(s.to_numpy(np.float64))
        member_sim[run] = np.mean(sims, 0)
    out = pd.DataFrame({f"sim:{k}": v for k, v in member_sim.items()}, index=pairs.index)
    final = np.zeros(len(pairs))
    for track, runs in meta["tracks"].items():
        m = (pairs.track == track).to_numpy()
        final[m] = np.mean([member_sim[r][m] for r in runs], 0)
    out["sim"] = final
    return out


def verify(name: str, zip_path: str | None = None) -> dict:
    """Rescore dev from the frozen files; compare with every member run's stored dev_sim and with the zip."""
    import zipfile

    from tv1 import estimate as E

    meta = json.loads((SYSTEMS / name / "system.json").read_text())
    pairs = D.dev_pairs()
    res = score(name, pairs)
    rep = {}
    # a score_override changes some rows on purpose: members are compared on the rows it leaves alone
    # (age_agree.langs: the other languages), the zip on all rows
    keep = np.ones(len(pairs), bool)
    langs = ((meta.get("score_override") or {}).get("age_agree") or {}).get("langs")
    if langs:
        keep = pairs.lang.isin(langs).to_numpy()
        rep["member_rows_compared"] = int(keep.sum())
    for run, m in meta["members"].items():
        rd = D.REPO / m["run_dir"]
        if meta.get("face_flip"):
            # flip systems: the member's flip-scored twin from tailor_v10/flip_score.py (<run>_flipb), if one exists
            refs = sorted(rd.parent.glob(f"*_{run}_flipb/dev_sim.parquet"))
            if not refs:
                rep[run] = None
                continue
            rd = refs[-1].parent
        ref = pd.read_parquet(rd / "dev_sim.parquet").sim.to_numpy(np.float64)
        rep[run] = float(np.abs(res[f"sim:{run}"].to_numpy() - ref)[keep].max())
    if zip_path:
        tmp = SYSTEMS / name / "verify_dev.zip"
        E.write_dev_zip(res.sim, pairs, tmp)
        za, zb = zipfile.ZipFile(tmp), zipfile.ZipFile(D.REPO / zip_path)
        diffs = []
        for n in sorted(za.namelist()):
            a = [ln.split() for ln in za.read(n).decode().split("\n") if ln.strip()]
            b = [ln.split() for ln in zb.read(n).decode().split("\n") if ln.strip()]
            assert [x[0] for x in a] == [x[0] for x in b], f"{n}: pair order differs"
            diffs.append(max(abs(float(x[1]) - float(y[1])) for x, y in zip(a, b, strict=True)))
        rep["zip_max_abs_diff"] = max(diffs)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freeze")
    f.add_argument("name")
    f.add_argument("--ng", required=True)
    f.add_argument("--g", required=True)
    f.add_argument("--snapshot", help="source:modality=N,modality=N")
    f.add_argument("--note", default="")
    f.add_argument("--face-flip", action="store_true", help="flip-averaged face embeddings at scoring time (tv2.flip)")
    f.add_argument("--score-override", help="YAML dict merged into every member's score config, e.g. "
                   "'{age_agree: {langs: [English]}}' (recorded in system.json)")
    v = sp.add_parser("verify")
    v.add_argument("name")
    v.add_argument("--zip")
    s = sp.add_parser("score")
    s.add_argument("name")
    s.add_argument("--source", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "freeze":
        limits = None
        if a.snapshot:
            src, rest = a.snapshot.split(":")
            limits = {src: {k: int(n) for k, n in (kv.split("=") for kv in rest.split(","))}}
        print(freeze(a.name, a.ng.split(","), a.g.split(","), limits, a.note,
                     yaml.safe_load(a.score_override) if a.score_override else None, a.face_flip))
    elif a.cmd == "verify":
        print(json.dumps(verify(a.name, a.zip), indent=1))
    else:
        p = pd.read_parquet(a.pairs)
        score(a.name, p, a.source).to_parquet(a.out)


if __name__ == "__main__":
    main()
