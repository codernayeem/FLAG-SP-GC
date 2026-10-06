"""Fine-tune the last blocks of the CLIP ViT-L/14 image tower inside the face branch (frozen features stay
frozen for every other encoder; voices stay cached embeddings).

python -m tv1.finetune tailor_v1/configs/ft.yaml [--name X] [--set k=v ...] [--no-est]

cfg["ft"]: {encoder: clip_vitl14, blocks: 4, lr: 1e-5, wd: 0.01}. The face input is the usual concatenation
(data.features order); the clip_vitl14 slice is recomputed from the dumped JPEG of each row (tv1.dump_faces)
by the partly trainable tower. Train/CV/dev all use the same JPEG round trip (quality 95).
"""

from __future__ import annotations

import argparse
import copy
import math
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import yaml

from tv1 import data as D
from tv1 import split as SP
from tv1.dump_faces import Faces, encode
from tv1.model import Model, cosine_schedule
from tv1.run import ROOT, evaluate, finish, set_key
from tv1.train import DEV, Sampler, cache_dim, identity_domains, make_center

CLIP = ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41")
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class ClipFT(torch.nn.Module):
    """CLIP vision tower; only the last `blocks` encoder layers, post-LN and projection are trainable."""

    def __init__(self, blocks: int):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection

        self.m = CLIPVisionModelWithProjection.from_pretrained(CLIP[0], revision=CLIP[1], dtype=torch.float32)
        self.m.requires_grad_(False)
        layers = self.m.vision_model.encoder.layers
        self.n_frozen = len(layers) - blocks
        for mod in [*layers[self.n_frozen:], self.m.vision_model.post_layernorm, self.m.visual_projection]:
            mod.requires_grad_(True)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: uint8 (n, 3, 224, 224) on the GPU -> L2-normalised image embedding (float32)."""
        vm = self.m.vision_model
        x = (img.float() / 255.0 - self.mean) / self.std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = vm.pre_layrnorm(vm.embeddings(x))
            for layer in vm.encoder.layers[: self.n_frozen]:
                h = layer(h, None, None)[0]
        h = h.detach()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in vm.encoder.layers[self.n_frozen :]:
                if self.training:  # keep only block inputs; recompute in backward (about 50 MB/image otherwise)
                    h = torch.utils.checkpoint.checkpoint(lambda t, m=layer: m(t, None, None)[0], h, use_reentrant=False)
                else:
                    h = layer(h, None, None)[0]
            e = self.m.visual_projection(vm.post_layernorm(h[:, 0]))
        return F.normalize(e.float(), dim=-1)


def decode_cpu(jpegs: list[bytes]) -> torch.Tensor:
    """PIL (libjpeg) decode -> uint8 (n, 3, 224, 224) on the CPU. nvjpeg (torchvision decode_jpeg on cuda) decodes
    these q95 4:2:0 files visibly differently (CLIP cosine to the raw image: mean 0.948 vs 0.996 with libjpeg)."""
    import io

    from PIL import Image

    im = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in jpegs])
    return torch.from_numpy(im).permute(0, 3, 1, 2).contiguous()


def decode(jpegs: list[bytes]) -> torch.Tensor:
    return decode_cpu(jpegs).to(DEV, non_blocking=True)


def slice_of(encoders: list[str], target: str) -> tuple[int, int, int]:
    """(start, end, k) of `target` inside the face input built by data.features."""
    emb = [e for e in encoders if e not in D.ATTR]
    start = 0
    for e in emb:
        if e == target:
            return start, start + cache_dim(e), len(emb)
        start += cache_dim(e)
    raise KeyError(target)


class FTX:
    """Array-like face input: cached bank rows with the fine-tuned slice recomputed from the JPEGs."""

    def __init__(self, base: np.ndarray, faces: Faces, net: ClipFT, sl: tuple[int, int, int], batch: int = 256):
        self.base, self.faces, self.net, self.sl, self.batch = base, faces, net, sl, batch
        self.shape = base.shape

    def __len__(self) -> int:
        return len(self.base)

    @torch.no_grad()
    def __getitem__(self, rows) -> np.ndarray:
        rows = np.asarray(rows)
        x = np.asarray(self.base[rows], np.float32)
        a, b, k = self.sl
        ok = np.flatnonzero(self.faces.has(rows))
        self.net.eval()
        for i in range(0, len(ok), self.batch):
            j = ok[i : i + self.batch]
            z = self.net(decode([self.faces.jpeg(r) for r in rows[j]]))
            x[j, a:b] = z.cpu().numpy() / math.sqrt(k)
        return x


def dev_face_fn(cfg: dict, net: ClipFT, sl):
    """Dev faces: cached features + the fine-tuned slice from the raw dev image (same r224 + JPEG round trip)."""
    from tailor.media import face_prep, load_image_file

    man = pd.read_parquet(D.FEAT / "challenge" / "manifest.parquet")
    man = man[man.modality == "face"].drop_duplicates("sha1").set_index("sha1")

    @torch.no_grad()
    def fn(sha1: np.ndarray) -> np.ndarray:
        x = D.dev_features("face", tuple(cfg["face"]), sha1)
        a, b, k = sl
        net.eval()
        for i in range(0, len(sha1), 256):
            jp = [encode(face_prep(load_image_file(man.ref[s]))["r224"]) for s in sha1[i : i + 256]]
            x[i : i + 256, a:b] = net(decode(jp)).cpu().numpy() / math.sqrt(k)
        return x

    return fn


def fit_ft(cfg: dict, fbank, vbank, held, faces: Faces, log=print):
    tcfg, fcfg = cfg["train"], cfg["ft"]
    torch.manual_seed(cfg.get("seed", 0))
    rng = np.random.default_rng(cfg.get("seed", 0))
    fr, vr = fbank.rows, vbank.rows
    fkeep = ~fr.identity.isin(held).to_numpy() & faces.has(np.arange(len(fr)))
    vkeep = ~vr.identity.isin(held).to_numpy()
    ids = sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep]))
    id_index = pd.Index(ids)
    vs = Sampler(vr, vbank.x, id_index, vkeep)
    # face rows per identity (CPU, for the loader thread)
    frows = np.flatnonzero(fkeep)
    fcls = id_index.get_indexer(fr.identity.to_numpy()[frows])
    frows, fcls = frows[fcls >= 0], fcls[fcls >= 0]
    order = np.argsort(fcls, kind="stable")
    frows, fcls = frows[order], fcls[order]
    fcount = np.bincount(fcls, minlength=len(ids))
    fstart = np.concatenate([[0], np.cumsum(fcount)[:-1]])

    from tv1.data import identity_gender

    sex = torch.as_tensor((identity_gender().reindex(id_index) == "m").to_numpy(), device=DEV)
    centers = (None, None)
    if cfg["model"].get("center"):
        centers = (make_center(cfg["face"], fbank, fkeep), make_center(cfg["voice"], vbank, vkeep))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(ids), cfg["model"], centers).to(DEV)
    net = ClipFT(fcfg.get("blocks", 4)).to(DEV)
    sl = slice_of(cfg["face"], fcfg.get("encoder", "clip_vitl14"))
    a, b, k = sl

    dom = identity_domains(vr[vkeep]).reindex(id_index).to_numpy()
    w = np.array([tcfg.get("domains", {}).get(d, 1.0) for d in dom], np.float64)
    w /= w.sum()
    batch, steps, warm = tcfg.get("batch", 256), tcfg.get("steps", 3000), tcfg.get("warmup", 200)
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": tcfg.get("lr", 1e-3), "weight_decay": tcfg.get("wd", 1e-4)},
        {"params": net.trainable(), "lr": fcfg.get("lr", 1e-5), "weight_decay": fcfg.get("wd", 0.01)},
    ])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, warm))

    q: queue.Queue = queue.Queue(maxsize=6)

    def loader():
        for _ in range(steps):
            y = rng.choice(len(ids), size=batch, replace=False, p=w)
            r = frows[fstart[y] + (rng.random(batch) * fcount[y]).astype(np.int64)]
            o = np.argsort(r)
            base = np.empty((batch, fbank.x.shape[1]), np.float32)
            base[o] = fbank.x[r[o]]
            q.put((y, base, decode_cpu([faces.jpeg(i) for i in r]).pin_memory()))

    th = threading.Thread(target=loader, daemon=True)
    th.start()
    model.train()
    net.train()
    t0, waited = time.time(), 0.0
    for step in range(steps):
        tw = time.time()
        y, base, jp = q.get()
        waited += time.time() - tw
        yt = torch.as_tensor(y, device=DEV)
        xf = torch.as_tensor(base, device=DEV)
        z = net(jp.to(DEV, non_blocking=True)) / math.sqrt(k)
        xf = torch.cat([xf[:, :a], z, xf[:, b:]], 1)
        out = model.loss(xf, vs.draw(yt), yt, sex)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 10) == 0:
            parts = " ".join(f"{kk}={float(v):.3f}" for kk, v in out.items())
            el = time.time() - t0
            log(f"  step {step + 1}/{steps} {parts} ({el:.0f}s, {(step + 1) * batch / el:.0f} img/s, "
                f"loader wait {waited:.0f}s, gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")
    model.eval()
    net.eval()
    return model, net, id_index, sl


def run(cfg: dict, log=print, estimate: bool = True) -> dict:
    t0 = time.time()
    name = cfg["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "runs" / f"{stamp}_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", fe), D.bank("voice", ve)
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    faces = Faces()
    log(f"[{name}] FT face {fe} {fbank.x.shape}, voice {ve} {vbank.x.shape}, jpegs {int(faces.has(np.arange(len(fbank.x))).sum())}")
    model, net, id_index, sl = fit_ft(cfg, fbank, vbank, held, faces, log)
    if cfg["ft"].get("save"):
        torch.save({"head": model.state_dict(), "clip": {k: v for k, v in net.state_dict().items()}}, out_dir / "model.pt")
    ftbank = D.Bank(FTX(fbank.x, faces, net, sl), fbank.rows)
    res = evaluate(cfg, model, id_index, ftbank, vbank, held, trials, out_dir, estimate, dev_face=dev_face_fn(cfg, net, sl))
    res["minutes"] = (time.time() - t0) / 60
    finish(stamp, name, cfg, res, out_dir, log)
    return res


def parity(n: int = 128) -> float:
    """Untrained ClipFT on dev-style inputs (r224, no JPEG) vs the cached clip_vitl14 features: min cosine."""
    from tailor.media import face_prep, load_image_file

    man = pd.read_parquet(D.FEAT / "challenge" / "manifest.parquet")
    man = man[man.modality == "face"].drop_duplicates("sha1").head(n)
    net = ClipFT(4).to(DEV).eval()
    img = np.stack([face_prep(load_image_file(r))["r224"] for r in man.ref])
    with torch.no_grad():
        z = net(torch.as_tensor(img, device=DEV).permute(0, 3, 1, 2).contiguous()).cpu().numpy()
    ref = D.gather("challenge", "clip_vitl14", man.sha1.to_numpy())
    return float((z * ref).sum(1).min())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name")
    ap.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    cfg = copy.deepcopy(yaml.safe_load(Path(a.config).read_text()))
    for kv in a.set:
        kk, v = kv.split("=", 1)
        set_key(cfg, kk, v)
    if a.name:
        cfg["name"] = a.name
    run(cfg, estimate=not a.no_est)


if __name__ == "__main__":
    main()
