"""Reproduce the FOP baseline on the provided features and build the day-1 direction-check zips.

No official v4 checkpoint is published and dev labels are hidden, so:
1. hold out 10 train identities (gender-stratified, seeded) and build local trial pairs from them;
2. train FOP on the other 60 with the organisers' hyperparameters, early-stopping on local EER;
3. retrain on all 70 identities for the selected number of epochs;
4. score the 4 dev lists with the organisers' score: L2 distance between face and voice embeddings.

This local protocol is temporary; P01 replaces it.

    python -m flag.baseline_fop
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from flag.baselines.fop import FOP, OrthogonalProjectionLoss, init_weights
from flag.config import LIST_KEYS, REPO_ROOT, get_paths
from flag.data.provided import load_all
from flag.ledger import git_sha
from flag.metrics import eer
from flag.submit import list_order, validate_zip, write_zip


@dataclass(frozen=True)
class FopConfig:
    seed: int = 1
    lr: float = 1e-5
    weight_decay: float = 0.01
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    min_delta: float = 0.0005
    alpha: float = 2.0
    dim_embed: int = 128
    fusion: str = "gated"
    holdout_male: int = 6
    holdout_female: int = 4


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def split_identities(train: pd.DataFrame, cfg: FopConfig) -> list[str]:
    rng = np.random.default_rng(cfg.seed)
    ids = train.drop_duplicates("identity").set_index("identity").gender
    male = sorted(ids[ids == "m"].index)
    female = sorted(ids[ids == "f"].index)
    picked = list(rng.choice(male, cfg.holdout_male, replace=False)) + list(
        rng.choice(female, cfg.holdout_female, replace=False)
    )
    return sorted(str(x) for x in picked)


def make_trials(rows: pd.DataFrame, seed: int, same_gender: bool) -> pd.DataFrame:
    """One trial per voice row: positive (face of another row, same identity) or negative, 50/50."""
    rng = np.random.default_rng(seed)
    rows = rows.reset_index(drop=True)
    by_id = rows.groupby("identity").indices
    trials = []
    for i, r in rows.iterrows():
        if rng.random() < 0.5:
            pool = [j for j in by_id[r.identity] if j != i] or [i]
            label = 1
        else:
            others = rows[
                (rows.identity != r.identity) & ((rows.gender == r.gender) | (not same_gender))
            ]
            pool = others.index.tolist()
            label = 0
        trials.append((i, int(rng.choice(pool)), label, r.identity))
    return pd.DataFrame(trials, columns=["voice_row", "face_row", "label", "identity"])


def embed(model: FOP, faces: np.ndarray, voices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        _, f, v = model(torch.from_numpy(faces), torch.from_numpy(voices))
    return f.numpy(), v.numpy()


def local_eer(model: FOP, faces, voices, trials: pd.DataFrame) -> float:
    f, v = embed(model, faces, voices)
    dist = np.linalg.norm(f[trials.face_row.to_numpy()] - v[trials.voice_row.to_numpy()], axis=1)
    return eer(trials.label.to_numpy(), -dist)  # similarity = -distance


def train_fop(faces, voices, labels, cfg: FopConfig, epochs: int, val=None):
    """Organiser training loop: one shuffle up front, fixed batches, last partial batch dropped."""
    seed_all(cfg.seed)
    n_class = int(labels.max()) + 1
    model = FOP(faces.shape[1], voices.shape[1], n_class, cfg.dim_embed, cfg.fusion)
    model.apply(init_weights)
    opt = torch.optim.Adam(model.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ce, opl = nn.CrossEntropyLoss(), OrthogonalProjectionLoss()

    perm = list(range(len(labels)))
    random.shuffle(perm)
    faces_t = torch.from_numpy(faces[perm])
    voices_t = torch.from_numpy(voices[perm])
    labels_t = torch.from_numpy(labels[perm])
    n_batches = len(labels) // cfg.batch_size

    history, best = [], (np.inf, 0, None)
    since = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for b in range(n_batches):
            sl = slice(b * cfg.batch_size, (b + 1) * cfg.batch_size)
            (feats, logits), _, _ = model(faces_t[sl], voices_t[sl])
            loss = ce(logits, labels_t[sl]) + cfg.alpha * opl(feats, labels_t[sl])[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        rec = {"epoch": epoch, "loss": total / n_batches}
        if val is not None:
            rec.update({k: local_eer(model, *v) for k, v in val.items()})
            score = rec["val_standard"]
            if score < best[0] - cfg.min_delta:
                best, since = (
                    score,
                    epoch,
                    {k: t.clone() for k, t in model.state_dict().items()},
                ), 0
            else:
                since += 1
        history.append(rec)
        if val is not None and since >= cfg.patience:
            break
    return model, pd.DataFrame(history), best


def main() -> int:
    cfg = FopConfig()
    paths = get_paths()
    rows, emb = load_all(paths)
    train = rows[rows.split == "train"].reset_index(drop=True)
    tr_idx = np.flatnonzero(rows.split == "train")
    faces, voices = emb["face"][tr_idx], emb["voice"][tr_idx]

    # 1-2. local model selection on 10 held-out identities
    held = split_identities(train, cfg)
    is_held = train.identity.isin(held).to_numpy()
    held_rows = train[is_held].reset_index(drop=True)
    hf, hv = faces[is_held], voices[is_held]
    val = {
        "val_standard": (hf, hv, make_trials(held_rows, cfg.seed, same_gender=False)),
        "val_gender": (hf, hv, make_trials(held_rows, cfg.seed + 1, same_gender=True)),
    }
    fit = ~is_held
    fit_labels = pd.factorize(train.identity[fit], sort=True)[0].astype(np.int64)
    _, history, (best_eer, best_epoch, _) = train_fop(
        faces[fit], voices[fit], fit_labels, cfg, cfg.max_epochs, val
    )
    print(f"held-out identities: {held}")
    print(f"selected epoch {best_epoch}: local standard EER {100 * best_eer:.2f}%")

    # 3. retrain on all 70 for the selected number of epochs
    all_labels = train.class_idx.to_numpy().astype(np.int64)
    model, _, _ = train_fop(faces, voices, all_labels, cfg, best_epoch)

    # 4. dev scores: L2 distance per list
    order = list_order(rows)
    dist = {}
    for track, lang in LIST_KEYS:
        sel = (rows.split == "dev") & (rows.track == track) & (rows.lang == lang)
        idx = np.flatnonzero(sel)
        f, v = embed(model, emb["face"][idx], emb["voice"][idx])
        dist[(track, lang)] = pd.Series(
            np.linalg.norm(f - v, axis=1), index=rows.pair_id.iloc[idx].to_numpy()
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO_ROOT / "runs" / f"{stamp}_fop_baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                **asdict(cfg),
                "held_out": held,
                "selected_epoch": int(best_epoch),
                "git_sha": git_sha(),
            },
            indent=2,
        )
    )
    history.to_csv(run_dir / "history.csv", index=False)
    pd.concat(
        [
            pd.DataFrame({"track": t, "lang": lang, "pair_id": s.index, "distance": s.values})
            for (t, lang), s in dist.items()
        ]
    ).to_parquet(run_dir / "dev_distances.parquet", index=False)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(cfg), "epochs": int(best_epoch)},
        run_dir / "fop.pt",
    )

    # Day-1 direction check. raw=True is allowed only here.
    subs = REPO_ROOT / "subs"
    asis = write_zip(dist, subs / "day1_baseline_asis.zip", order, raw=True)
    negated = write_zip(
        {k: -s for k, s in dist.items()}, subs / "day1_baseline_negated.zip", order, raw=True
    )
    for z in (asis, negated):
        problems = validate_zip(z, order)
        print(f"{z.name}: {'valid' if not problems else problems}")
        if problems:
            return 1
    last = history.iloc[best_epoch - 1]
    print(f"run dir: {run_dir}")
    print(
        f"local EER at selected epoch: standard {100 * last.val_standard:.2f}%, gender {100 * last.val_gender:.2f}%"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
