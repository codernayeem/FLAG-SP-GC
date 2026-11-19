"""Model selection study on the training-data validation set (502 held-out training identities, 240 lists).

Uses final_sub/fvmatch read-only (rows, identity groups, validation ids and lists, scorer, model). The trainer
below is fvmatch.train.fit step for step (same RNG calls in the same order), except that the features come from
one bank per encoder (work/encbank/<modality>__<encoder>.npy: L2-normalised float16 rows of rows_table), so any
encoder combination can be trained without building a combined bank. The per-block centering and L2 in the tower
make the input independent of the block scale, so a combination is the concatenation of its blocks / sqrt(k).

Fixed in every run (design choices, not selected here): 1000 updates of a 4000-step cosine schedule, warm-up 200,
weight decay 1e-4, same-gender loss weight 1.0, hard batches 0.35 x 64 identities mined with facenet +
wespeaker_r293 (the mining encoders do not change with the combination), data shares of configs/system.yaml,
scoring cues of configs/system.yaml. Metric: fvmatch.validate.summary 'mean' (mean of the two tracks; each track
= mean of heard and unheard group means).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.environ.setdefault("FVM_DATA", str(REPO / "tailor_data" / "work" / "msel" / "fvdata"))
sys.path.insert(0, str(REPO / "final_sub"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from fvmatch import data as D  # noqa: E402
from fvmatch import paths  # noqa: E402
from fvmatch import score as SC  # noqa: E402
from fvmatch import split as SP  # noqa: E402
from fvmatch import train as T  # noqa: E402
from fvmatch import validate as V  # noqa: E402
from fvmatch.model import Center, Model, blocks_of, cosine_schedule  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MINE = {"face": "facenet", "voice": "wespeaker_r293"}
RESULTS = HERE / "results"
SYSTEM = T.load_config()

FACE_POOL = ["adaface_ir101", "adaface_ir50", "arcface_r100", "arcface_r50", "clip_bigg14", "clip_vith14",
             "clip_vitl14", "dfn5b_vith14", "dinov2_vitl14", "facenet", "farl_b16", "metaclip2_g14",
             "metaclip2_vith14", "pe_core_g14", "pe_core_l14", "senet50_vggface2", "siglip2_g16", "siglip2_so400m",
             "vggface_fc7"]
VOICE_POOL = ["aud24_l6", "aud24_l9", "aud24_l12", "aud24_l15", "aud24_l18", "aud24_hidden", "aud6_hidden",
              "audemo_l6", "audemo_l12", "ecapa2", "ecapa_org", "ecapa_sb", "redimnet2_b6", "redimnet_m",
              "vb2_samr100", "vb2_samr100ft", "wavlm_sv", "wespeaker_r293", "wespeaker_r34"]


# ------------------------------------------------------------------------------------------------ banks
def bank_path(mod: str, enc: str) -> Path:
    return paths.work() / "encbank" / f"{mod}__{enc}__{len(D.rows_table(mod))}.npy"


def build_bank(mod: str, enc: str) -> Path:
    p = bank_path(mod, enc)
    if p.exists():
        return p
    rt = D.rows_table(mod)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, "w+", np.float16, (len(rt), D.cache_dim(enc)))
    for source, sub in rt.groupby("source", sort=False):
        idx = sub.index.to_numpy()
        for a in range(0, len(idx), 50000):
            j = idx[a: a + 50000]
            x[j[0]: j[-1] + 1] = D.gather(source, enc, sub.sha1.to_numpy()[a: a + 50000])
    x.flush()
    del x
    tmp.rename(p)
    return p


_MM: dict = {}


def mm(mod: str, enc: str) -> np.ndarray:
    k = (mod, enc)
    if k not in _MM:
        _MM[k] = np.load(build_bank(mod, enc), mmap_mode="r")
    return _MM[k]


def warm(mod: str, encs) -> None:
    """Read the bank files once sequentially so random row reads hit the page cache."""
    for e in encs:
        with open(bank_path(mod, e), "rb") as fh:
            while fh.read(1 << 26):
                pass


# ------------------------------------------------------------------------------------------------ trainer
_COMBO: dict = {}


def combo(mod: str, encs: list[str]) -> torch.Tensor:
    """Concatenated blocks / sqrt(k) of one combination as one host float16 tensor (the last combination of each
    modality is kept, so the fixed modality is built once per process)."""
    key = (mod, tuple(encs))
    if _COMBO.get(mod, (None,))[0] != key:
        _COMBO.pop(mod, None)
        r = np.float32(1 / np.sqrt(len(encs)))
        mats = [mm(mod, e) for e in encs]
        n = mats[0].shape[0]
        x = torch.empty((n, sum(m.shape[1] for m in mats)), dtype=torch.float16)
        xn = x.numpy()
        c0 = 0
        for m in mats:
            for a in range(0, n, 100000):
                xn[a: a + 100000, c0: c0 + m.shape[1]] = (np.asarray(m[a: a + 100000], np.float32) * r)
            c0 += m.shape[1]
        _COMBO[mod] = (key, x)
    return _COMBO[mod][1]


class ColSampler:
    """fvmatch.train.Sampler (host-bank path) on a combination tensor."""

    def __init__(self, rows: pd.DataFrame, x: torch.Tensor, id_index: pd.Index, keep: np.ndarray):
        rows = rows[keep]
        cls = id_index.get_indexer(rows.identity)
        ok = cls >= 0
        bank_rows, cls = rows.index.to_numpy()[ok], cls[ok]
        order = np.argsort(cls, kind="stable")
        self.rows = torch.as_tensor(bank_rows[order], device=DEV)
        counts = np.bincount(cls, minlength=len(id_index))
        self.count = torch.as_tensor(counts, device=DEV)
        self.start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=DEV)
        self.x = x

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        r = self.rows[self.start[ids] + off]
        return self.x.index_select(0, r.cpu()).to(DEV).float()


_MEAN: dict = {}
_CENT: dict = {}


def make_center(encs: list[str], mod: str, keep: np.ndarray, n: int = 200000) -> Center:
    k = len(encs)
    rows = np.flatnonzero(keep)
    rows = np.sort(np.random.default_rng(0).choice(rows, size=min(n, len(rows)), replace=False))
    means = []
    for e in encs:
        ck = (mod, e, len(rows), int(rows[:50].sum()))
        if ck not in _MEAN:
            m = mm(mod, e)
            tot = np.zeros(m.shape[1], np.float64)
            for a in range(0, len(rows), 20000):
                tot += np.asarray(m[rows[a: a + 20000]], np.float32).sum(0)
            _MEAN[ck] = torch.as_tensor((tot / len(rows)).astype(np.float32))  # = mean(block/sqrt(k)) * sqrt(k)
        means.append(_MEAN[ck])
    return Center(blocks_of([mm(mod, e).shape[1] for e in encs]), means)


def centroids(mod: str, rows_mask: np.ndarray, cls: np.ndarray, n_id: int) -> torch.Tensor:
    ck = (mod, int(rows_mask.sum()), n_id)
    if ck not in _CENT:
        _CENT[ck] = _centroids(mod, rows_mask, cls, n_id)
    return _CENT[ck]


def _centroids(mod: str, rows_mask: np.ndarray, cls: np.ndarray, n_id: int) -> torch.Tensor:
    m = mm(mod, MINE[mod])
    idx = np.flatnonzero(rows_mask)
    c = np.zeros((n_id, m.shape[1]), np.float64)
    for a in range(0, len(idx), 100000):
        j = idx[a: a + 100000]
        np.add.at(c, cls[j], np.asarray(m[j], np.float32))
    return torch.nn.functional.normalize(torch.as_tensor(c, dtype=torch.float32, device=DEV), dim=1)


def fit(cfg: dict, held: set[str], seed: int):
    tcfg, mcfg = cfg["train"], cfg["model"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    fkeep = ~fr.identity.isin(held).to_numpy()
    vkeep = ~vr.identity.isin(held).to_numpy()
    id_index = pd.Index(sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep])))
    w = T.identity_weights(vr[vkeep], id_index, tcfg)
    active = int((w > 0).sum())
    fs = ColSampler(fr, combo("face", cfg["face"]), id_index, fkeep)
    vs = ColSampler(vr, combo("voice", cfg["voice"]), id_index, vkeep)
    sex = torch.as_tensor((D.identity_gender().reindex(id_index) == "m").to_numpy(), device=DEV)
    centers = (make_center(cfg["face"], "face", fkeep), make_center(cfg["voice"], "voice", vkeep))
    fdim = sum(mm("face", e).shape[1] for e in cfg["face"])
    vdim = sum(mm("voice", e).shape[1] for e in cfg["voice"])
    model = Model(fdim, vdim, mcfg, centers)
    torch.randn(len(id_index), mcfg.get("dim", 256))  # same RNG stream as fvmatch.train.fit
    model = model.to(DEV)

    steps, stop = tcfg["steps"], tcfg.get("stop", tcfg["steps"])
    batch = min(tcfg.get("batch", 512), active)
    warm_ = int(tcfg.get("warmup", 200))
    wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    hb = tcfg.get("hard_batches", 0.0)
    if hb > 0:
        k = min(tcfg.get("hard_ids", 64), len(id_index))
        fcls, vcls = id_index.get_indexer(fr.identity), id_index.get_indexer(vr.identity)
        cf = centroids("face", fkeep & (fcls >= 0), fcls, len(id_index))
        cv = centroids("voice", vkeep & (vcls >= 0), vcls, len(id_index))
        sim = (cf @ cf.T + cv @ cv.T).masked_fill(sex[:, None] != sex[None, :], -1e4)
        nbr = sim.topk(k, dim=1).indices
        del sim
        per = max(1, batch // k)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.get("lr", 1e-3), weight_decay=tcfg.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, max(1, warm_)))
    tau, w_wg = mcfg.get("tau", 0.07), mcfg.get("w_wg", 0.0)
    model.train()
    for step in range(stop):
        if hb > 0 and torch.rand(()) < hb:
            a = torch.multinomial(wt, 1)
            y = nbr[a[0]].repeat_interleave(per)
        else:
            y = torch.multinomial(wt, batch, replacement=False)
        f = model.face(fs.draw(y))
        v = model.voice(vs.draw(y))
        loss = T.supcon(f, v, y, tau)
        if w_wg:
            g = sex[y]
            loss = loss + w_wg * T.supcon(f, v, y, tau, keep=g[:, None] == g[None, :])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


# ------------------------------------------------------------------------------------------------ validation
_CTX: dict = {}


def context():
    if not _CTX:
        t = SP.validation_lists()
        held = set(SP.validation_ids())
        _CTX.update(t=t, held=held, age=tuple(SC.age_calibration(held)))
        for mod in ("face", "voice"):
            rt = D.rows_table(mod)
            mi = pd.MultiIndex.from_arrays([rt.source, rt.sha1])
            r = mi.get_indexer(pd.MultiIndex.from_arrays([t[f"{mod}_source"], t[f"{mod}_sha1"]]))
            assert (r >= 0).all()
            _CTX[f"{mod}_rows"] = r
    return _CTX


@torch.no_grad()
def embed(tower, mod: str, encs: list[str], rows: np.ndarray) -> np.ndarray:
    u, inv = np.unique(rows, return_inverse=True)
    r = np.float32(1 / np.sqrt(len(encs)))
    x = np.concatenate([(mm(mod, e)[u].astype(np.float32) * r) for e in encs], axis=1)
    z = tower(torch.as_tensor(x, device=DEV)).cpu().numpy()
    return z[inv]


def evaluate(model, cfg: dict) -> dict:
    c = context()
    t = c["t"]
    fz = embed(model.face, "face", cfg["face"], c["face_rows"])
    vz = embed(model.voice, "voice", cfg["voice"], c["voice_rows"])
    track = t.cell.str.split("/").str[1].to_numpy()
    sim = SC.score_pairs(cfg["score"], c["age"], fz, vz, track, t.face_source.to_numpy(), t.face_sha1.to_numpy(),
                         t.voice_source.to_numpy(), t.voice_sha1.to_numpy())
    g = V.report(t, sim)
    out = V.summary(g)
    for (dom, sp), x in g.groupby(["data", "speech"]):
        out[f"{dom}|{sp}"] = float(x.eer.mean())
    return out


# ------------------------------------------------------------------------------------------------ runs
def put(cfg: dict, key: str, value) -> None:
    *head, last = key.split(".")
    for k in head:
        cfg = cfg[k]
    if last not in cfg:
        raise KeyError(key)
    cfg[last] = value


def make_config(face=None, voice=None, over: dict | None = None) -> dict:
    c = copy.deepcopy(SYSTEM)
    if face is not None:
        c["face"] = list(face)
    if voice is not None:
        c["voice"] = list(voice)
    for k, v in (over or {}).items():
        put(c, k, v)
    return c


def run_key(stage: str, face, voice, over: dict | None, seed: int) -> str:
    return json.dumps({"stage": stage, "face": sorted(face), "voice": sorted(voice), "over": over or {},
                       "seed": seed}, sort_keys=True)


def done_runs(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    return {k: row for k, row in zip(r.key, r.to_dict("records"))}


def run(stage: str, path: Path, face, voice, over: dict | None = None, seed: int = 0) -> dict:
    """Train + validate one configuration (resumable: a finished key is read back from path)."""
    face = list(face) if face is not None else SYSTEM["face"]
    voice = list(voice) if voice is not None else SYSTEM["voice"]
    key = run_key(stage, face, voice, over, seed)
    d = done_runs(path)
    if key in d:
        return d[key]
    cfg = make_config(face, voice, over)
    held = context()["held"]
    t0 = time.time()
    model = fit(cfg, held, seed)
    res = evaluate(model, cfg)
    del model
    torch.cuda.empty_cache()
    row = {"key": key, "stage": stage, "face": "+".join(face), "voice": "+".join(voice),
           "over": json.dumps(over or {}, sort_keys=True), "seed": seed, "n_face": len(face),
           "n_voice": len(voice), **res, "secs": round(time.time() - t0, 1), "host": os.uname().nodename}
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"[{stage}] seed {seed} mean {res['mean']:.3f} ng {res['no_gender']:.3f} g {res['gender']:.3f} "
          f"({row['secs']}s) face={len(face)} voice={len(voice)} over={over or {}}", flush=True)
    return row


def short(h: str) -> str:
    return hashlib.sha1(h.encode()).hexdigest()[:8]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["banks", "check"])
    ap.add_argument("--mod", default="both")
    ap.add_argument("--encs", default="")
    a = ap.parse_args()
    if a.cmd == "banks":
        mods = ["face", "voice"] if a.mod == "both" else [a.mod]
        for mod in mods:
            encs = a.encs.split(",") if a.encs else (FACE_POOL if mod == "face" else VOICE_POOL)
            for e in encs:
                t0 = time.time()
                build_bank(mod, e)
                print(f"bank {mod} {e} {time.time() - t0:.0f}s", flush=True)
    elif a.cmd == "check":
        # the system configuration, seed 0: must match the fvmatch config study (base seed 0: 8.967 / 13.675)
        print(run("check", RESULTS / "check.csv", None, None, None, 0))
