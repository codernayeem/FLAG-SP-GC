"""The one-command eval path and its dev dry run.

run_eval: index lists -> report new files -> verify manifest -> score -> write zip -> validate ->
risk checklist -> ledger entry (phase "eval"). dry_run: the same path on the dev lists with
shuffled pair ids, un-shuffled and compared with the dev zip written directly.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from flag import ledger
from flag.config import LIST_KEYS, REPO_ROOT
from flag.eval_phase import check, lists, manifest
from flag.submit import list_order, read_zip, validate_zip, write_zip

DRY_RUN_SIGN = 1  # the dry run compares two zips written with the same sign; its value is moot
ID_MAP = "id_map.csv"


@dataclass
class EvalResult:
    zip_path: Path
    index_path: Path
    new_faces: int
    new_voices: int
    commands: list[str]
    checks: list[check.Item] = field(default_factory=list)
    sub_id: str | None = None


def _default_data_root(base: Path) -> Path:
    """FLAG_DATA if the lists live under it (so Kaggle jobs resolve paths), else the list root."""
    env = os.environ.get("FLAG_DATA")
    if env:
        root = Path(env).resolve()
        if base == root or root in base.parents:
            return root
    return base


def _by_list(index: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    return {
        (t, lang): index[(index.track == t) & (index.lang == lang)].sort_values("row_in_list")
        for t, lang in LIST_KEYS
    }


def report_new_files(
    index: pd.DataFrame, encoders: dict[str, list[str]], out_dir: Path, feat_root: Path | None
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    new = {m: lists.new_files(index, m, encoders.get(m, []), feat_root) for m in ("face", "voice")}
    paths = {}
    for m, rows in new.items():
        paths[m] = out_dir / f"new_{m}s_index.parquet"
        if not rows.empty:
            rows.to_parquet(paths[m], index=False)
        n_files = rows[f"{m}_sha1"].nunique()
        print(f"{m}s: {index[f'{m}_sha1'].nunique()} unique, {n_files} not in every cache")
    cmds = lists.kaggle_commands(new, encoders, paths)
    for c in cmds:
        print("extract new files with:\n  " + c)
    if cmds:
        print("(the new files must first be in the private data dataset under FLAG_DATA)")
    return new, cmds


def run_eval(
    eval_dir: str | Path,
    manifest_path: str | Path,
    out_dir: str | Path | None = None,
    name: str = "eval",
    hypothesis: str | None = None,
    dry_run: bool = False,
    data_root: str | Path | None = None,
    feat_root: Path | None = None,
    ledger_path: Path = ledger.LEDGER,
    faces_report: str | Path | None = None,
    sign: int | None = None,
) -> EvalResult:
    """Score the eval lists with the frozen pipeline. dry_run: no ledger entry."""
    base = lists.list_root(eval_dir)
    data_root = Path(data_root).resolve() if data_root else _default_data_root(base)
    index = lists.index_lists(base, split="eval", data_root=data_root)
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "subs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / f"{name}_index.parquet"
    index.to_parquet(index_path, index=False)
    print(f"indexed {len(index)} eval pairs from {base}")

    m = manifest.load(manifest_path)
    new, cmds = report_new_files(index, m["encoders"], out_dir, feat_root)
    score_lists = manifest.load_backend(m)
    scores = score_lists(_by_list(index))

    order = list_order(index, split="eval")
    zip_path = write_zip(scores, out_dir / f"{name}.zip", order, sign=sign)
    problems = validate_zip(zip_path, order)
    if problems:
        raise RuntimeError(f"{zip_path} failed validation: {problems}")
    items = check.run_checks(
        zip_path, order, ledger_path, faces_report, check_sign_evidence=not dry_run
    )
    for it in items:
        print(it)
    res = EvalResult(
        zip_path,
        index_path,
        new["face"].face_sha1.nunique(),
        new["voice"].voice_sha1.nunique(),
        cmds,
        items,
    )
    if dry_run:
        print(f"dry run: {zip_path} written and validated; no ledger entry")
        return res
    if check.failed(items):
        raise RuntimeError("risk checklist has FAIL items; fix them before adding to the ledger")
    sha8 = manifest.manifest_sha1(manifest_path)[:8]
    res.sub_id = ledger.add(
        str(zip_path),
        hypothesis or f"{name}: frozen pipeline {sha8}",
        run_ids=",".join(Path(r["dir"]).name for r in m["runs"]),
        config_hash=sha8,
        phase="eval",
        local=manifest.local_eers(m),
        path=ledger_path,
    )
    return res


# ---------------------------------------------------------------------------
# Dry run on dev
# ---------------------------------------------------------------------------


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_fake_eval(dev_root: str | Path, fake_root: Path, seed: int = 0) -> pd.DataFrame:
    """Copy the dev lists (and files) to `fake_root` with rows permuted and pair ids renamed.

    Returns the id map (track, lang, dev_pair_id, eval_pair_id), also saved as id_map.csv.
    """
    base = lists.list_root(dev_root)
    rng = np.random.default_rng(seed)
    maps = []
    for track, lang in LIST_KEYS:
        src_list = base / track / f"{lang}_test.txt"
        rows = lists._read_one(src_list)
        perm = rng.permutation(len(rows))
        new_ids = [f"ev_{track}_{lang}_{k:06d}" for k in range(len(rows))]
        lines = []
        for k, j in enumerate(perm):
            r = rows[j]
            for rel in (r["voice"], r["face"]):
                _link_or_copy(src_list.parent / rel, fake_root / track / rel)
            lines.append(f"{new_ids[k]} {r['voice']} {r['face']}")
            maps.append((track, lang, r["pair_id"], new_ids[k]))
        dst = fake_root / track / f"{lang}_test.txt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    id_map = pd.DataFrame(maps, columns=["track", "lang", "dev_pair_id", "eval_pair_id"])
    id_map.to_csv(fake_root.parent / ID_MAP, index=False)
    return id_map


def _dev_scores(run_dir: Path) -> dict[tuple[str, str], pd.Series]:
    df = pd.read_parquet(run_dir / "dev_scores.parquet")
    return {
        (t, lang): g.set_index("pair_id").similarity
        for (t, lang), g in df.groupby(["track", "lang"])
    }


def dry_run(
    dev_root: str | Path, run_dir: str | Path, work: str | Path, seed: int = 0
) -> dict[str, Path]:
    """End-to-end rehearsal; raises AssertionError if the un-shuffled eval zip != the dev zip."""
    work, run_dir = Path(work), Path(run_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    dev_index = lists.index_lists(dev_root, split="dev")
    dev_index_path = work / "dev_index.parquet"
    dev_index.to_parquet(dev_index_path, index=False)

    dev_order = list_order(dev_index, split="dev")
    direct = write_zip(_dev_scores(run_dir), work / "dev_direct.zip", dev_order, sign=DRY_RUN_SIGN)

    manifest_path = work / "frozen_manifest.json"
    manifest.freeze([run_dir], dev_index_path, manifest_path)
    id_map = make_fake_eval(dev_root, work / "fake_eval", seed)
    res = run_eval(
        work / "fake_eval",
        manifest_path,
        out_dir=work / "out",
        name="dry_run",
        dry_run=True,
        feat_root=work / "no_features",
        sign=DRY_RUN_SIGN,
    )

    got, want = read_zip(res.zip_path), read_zip(direct)
    back = id_map.set_index(["track", "lang", "eval_pair_id"]).dev_pair_id
    for t, lang in LIST_KEYS:
        s = got[(t, lang)]
        dev_ids = back.loc[[(t, lang, i) for i in s.index]].to_numpy()
        unshuffled = pd.Series(s.to_numpy(), index=dev_ids).reindex(dev_order[(t, lang)])
        ref = want[(t, lang)]
        if list(ref.index) != dev_order[(t, lang)]:
            raise AssertionError(f"{t}/{lang}: direct dev zip out of list order")
        if not np.array_equal(unshuffled.to_numpy(), ref.to_numpy()):
            n = int((unshuffled.to_numpy() != ref.to_numpy()).sum())
            raise AssertionError(f"{t}/{lang}: {n} scores differ after un-shuffling")
    print(f"dry run OK: eval path reproduces the dev zip bit for bit ({work})")
    return {"dev_zip": direct, "eval_zip": res.zip_path, "id_map": work / ID_MAP}
