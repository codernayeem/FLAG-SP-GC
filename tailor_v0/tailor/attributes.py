"""Face and voice attribute models (age, gender, language) on the GPU.

Inputs come straight from the CPU workers: faces as loose BGR uint8 images ('bgr'), voices as
16 kHz mono float32 full clips ('wav'). None of these models is used as an identity encoder; they
give side information (gender/age/language) for scoring steps and diagnostics.

Face
  mivolo_v2              [age_years, p_male]   iitolstykh/mivolo_v2 (HF remote code, needs the
                         `mivolo` package for create_timm_model/VOLO; see _mivolo_compat).
                         Face crop = the SCRFD box from flag.features.face.Aligner as is (the model
                         card crops the raw detector box, no expansion), letterboxed to 384 by the
                         model's own image processor, BGR input, body input None (zeros), fp16.
  insightface_genderage  [p_male, age]         buffalo_l genderage on (bgr, bbox) via
                         flag.features.face.GenderAge (reproduces the old SKT face_attr).
Voice
  audeering_age_gender   [age_years, p_female, p_male, p_child]  whole clip (centre 30 s if longer),
                         processor normalisation, batch 1 per length group (the model card forward
                         takes no attention mask)
  moorlee_gender         [p_male]  speechbrain spkrec-ecapa-voxceleb embedding (whole clip, as the
                         repo's predict.py; clips > 60 s use the first 30 s as predict.py does)
                         -> scaler.pkl -> logreg.pkl. p_male = 1 - p_female (continuous; the repo's
                         0.05 female-recall threshold is left to the caller).
  commonlanguage_lid     (B, D) L2-normalised ECAPA language embedding, and
  commonlanguage_lid_probs  (B, 45) probabilities in label_encoder order (meta columns).
No Bengali-trained model is used here (CommonLanguage has no Bengali; moorlee head trained on
FLEURS en/hi/ta; audeering: see the note in META about Common Voice, unverified).
"""

from __future__ import annotations

import os
import sys
import types

import numpy as np

from tailor.encoders import DEVICE, TIMER, cache_dir, l2n, sorted_batches

MIVOLO = ("iitolstykh/mivolo_v2", "53393526c220e34cdd7b722b36d22b6f9e5f4241")
MIVOLO_GIT = "https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188"
AUDEERING = ("audeering/wav2vec2-large-robust-6-ft-age-gender", "a681b720dafd12b9dd7b6d13fb437c7b6b197fd3")
MOORLEE = ("moorlee/gender-voice-classifier-ecapa", "d90363027755e50dcdeb33701419261e1dd9a6c3")
ECAPA_SB = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")
COMMONLANG = ("speechbrain/lang-id-commonlanguage_ecapa", "9d809a7e1fdf48afa53e1b41ee8ae0af9ce46308")

SR = 16000
AUD_MAX_SEC = 30  # audeering: centre crop of longer clips
MOORLEE_LONG_SEC = 60  # moorlee predict.py: above this, first 30 s
MOORLEE_LONG_KEEP = 30
FACE_COLUMNS = {
    "mivolo_v2": ["age_years", "p_male"],
    "insightface_genderage": ["p_male", "age_years"],
}
VOICE_COLUMNS = {
    "audeering_age_gender": ["age_years", "p_female", "p_male", "p_child"],
    "moorlee_gender": ["p_male"],
}


# ---------------------------------------------------------------------------------------------
# Small pure helpers (tested without GPU or weights)
# ---------------------------------------------------------------------------------------------
def centre_crop(wav: np.ndarray, max_samples: int) -> np.ndarray:
    """Centre `max_samples` of a longer clip; shorter clips are returned unchanged."""
    n = len(wav)
    if n <= max_samples:
        return wav
    s = (n - max_samples) // 2
    return wav[s : s + max_samples]


def moorlee_crop(wav: np.ndarray) -> np.ndarray:
    """predict.py: clips longer than 60 s keep their first 30 s, everything else is used whole."""
    return wav[: MOORLEE_LONG_KEEP * SR] if len(wav) > MOORLEE_LONG_SEC * SR else wav


def probs_from_scores(x: np.ndarray) -> np.ndarray:
    """Rows of log-probabilities or logits -> probabilities summing to 1."""
    x = np.asarray(x, np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def p_male_from_p_female(p_female: np.ndarray) -> np.ndarray:
    return (1.0 - np.asarray(p_female, np.float32)).reshape(-1, 1)


def group_by_length(lengths: list[int], max_batch: int = 8) -> list[list[int]]:
    """Indices grouped by exact length (no padding, so no attention mask is needed)."""
    g: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        g.setdefault(n, []).append(i)
    return [ix[j : j + max_batch] for ix in g.values() for j in range(0, len(ix), max_batch)]


def _mivolo_compat() -> None:
    """The mivolo package (written for timm 0.8.13.dev0) imports names that timm 1.x removed and
    passes VOLO arguments positionally in the old order. Shim both at runtime; weights unchanged.
    1) provide mivolo.model.create_timm_model.create_model = timm.create_model(pretrained=False)
    2) map positional VOLO arguments back to keywords (timm 1.x inserted pos_drop_rate)."""
    if "mivolo.model.create_timm_model" in sys.modules:
        return
    import timm
    import timm.models.volo as v

    old = ["layers", "img_size", "in_chans", "num_classes", "global_pool", "patch_size", "stem_hidden_dim",
           "embed_dims", "num_heads", "downsamples", "outlook_attention", "mlp_ratio", "qkv_bias", "drop_rate",
           "attn_drop_rate", "drop_path_rate", "norm_layer", "post_layers", "use_aux_head", "use_mix_token",
           "pooling_scale"]
    orig = v.VOLO.__init__

    def init(self, *a, **k):
        k.update(dict(zip(old, a, strict=False)))
        return orig(self, **k)

    v.VOLO.__init__ = init
    import mivolo.model.mivolo_model  # noqa: F401  (registers mivolo_d1_384 with timm)

    m = types.ModuleType("mivolo.model.create_timm_model")
    m.create_model = lambda model_name, num_classes, in_chans, pretrained=False, **kw: timm.create_model(
        model_name, num_classes=num_classes, in_chans=in_chans, pretrained=False, **kw
    )
    sys.modules["mivolo.model.create_timm_model"] = m


# ---------------------------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------------------------
class FaceAttrGPU:
    BATCH = 32

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor

        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        from flag.features.face import Aligner, GenderAge

        _mivolo_compat()
        self.torch = torch
        self.aligner = Aligner()
        self.pool = ThreadPoolExecutor(6)
        self.genderage = GenderAge()
        repo, rev = MIVOLO
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, revision=rev, trust_remote_code=True, dtype=torch.float16
        ).to(DEVICE).eval()
        self.proc = AutoImageProcessor.from_pretrained(repo, revision=rev, trust_remote_code=True)
        self.body_zero = self.proc(images=[None])["pixel_values"][0]  # normalised zeros, as the card does for None
        crop = "SCRFD box (flag.features.face.Aligner) in original coordinates, clipped to the image"
        self.meta = {
            "mivolo_v2": {
                "checkpoint": f"hf:{repo}@{rev}", "code": MIVOLO_GIT, "license": "apache-2.0 (model card)",
                "training_data": "model card: 'proprietary and open-source datasets' (not itemised)",
                "preprocessing": f"{crop}; model image processor (384 letterbox, ImageNet mean/std, BGR->RGB inside "
                "prepare_classification_images); body input None (zero image); fp16; p_male = softmax(raw_gender)[0] "
                "(config gender_id2label 0=male); age = age_output (years). Compat shim: timm 1.x (see _mivolo_compat)",
                "columns": FACE_COLUMNS["mivolo_v2"],
            },
            "insightface_genderage": {
                "checkpoint": "insightface buffalo_l/genderage.onnx", "training_data": "insightface model zoo, not itemised (unverified)",
                "preprocessing": f"{crop}; transform 1.5x box scale, 96 px, swapRB", "columns": FACE_COLUMNS["insightface_genderage"],
            },
        }

    def _detect(self, bgr: np.ndarray):
        det = self.aligner(bgr)
        h, w = bgr.shape[:2]
        b = det.bbox.astype(np.float64).copy()
        b[[0, 2]] = b[[0, 2]].clip(0, w)
        b[[1, 3]] = b[[1, 3]].clip(0, h)
        if b[2] - b[0] < 2 or b[3] - b[1] < 2:
            b = np.array([0, 0, w, h], np.float64)
        return det, b

    def _crop(self, bgr: np.ndarray, b: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        return bgr[y1:y2, x1:x2]

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        imgs = [it["bgr"] for it in items]
        dets = TIMER("attr_detect", lambda: list(self.pool.map(self._detect, imgs)))
        ig = TIMER(
            "insightface_genderage",
            lambda: np.array([self.genderage(im, b) for im, (_, b) in zip(imgs, dets, strict=True)], np.float32),
        )  # (p_male, age)

        def mivolo():
            out = []
            for i in range(0, len(items), self.BATCH):
                crops = [self._crop(im, b) for im, (_, b) in zip(imgs[i : i + self.BATCH], dets[i : i + self.BATCH], strict=True)]
                x = self.proc(images=crops)["pixel_values"].to(DEVICE, torch.float16)
                body = self.body_zero.unsqueeze(0).expand(len(crops), -1, -1, -1).to(DEVICE, torch.float16)
                with torch.no_grad():
                    o = self.model(faces_input=x, body_input=body)
                p_male = o.raw_gender_output.float().softmax(-1)[:, 0]
                out.append(torch.stack([o.age_output.float().reshape(-1), p_male], 1).cpu().numpy())
            return np.concatenate(out).astype(np.float32)

        return {"mivolo_v2": TIMER("mivolo_v2", mivolo), "insightface_genderage": ig}


# ---------------------------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------------------------
class AgeGenderModel:
    """Factory for the audeering model exactly as its card defines it (built lazily: needs transformers)."""

    @staticmethod
    def build():
        import torch
        import torch.nn as nn
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

        class ModelHead(nn.Module):
            def __init__(self, config, num_labels):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, num_labels)

            def forward(self, features, **kwargs):
                x = self.dropout(features)
                x = torch.tanh(self.dense(x))
                x = self.dropout(x)
                return self.out_proj(x)

        class AgeGender(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.config = config
                self.wav2vec2 = Wav2Vec2Model(config)
                self.age = ModelHead(config, 1)
                self.gender = ModelHead(config, 3)
                self.init_weights()

            def forward(self, input_values):
                hidden_states = torch.mean(self.wav2vec2(input_values)[0], dim=1)
                return hidden_states, self.age(hidden_states), torch.softmax(self.gender(hidden_states), dim=1)

        return AgeGender


class VoiceAttrGPU:
    def __init__(self, fp16_audeering: bool = True):
        import joblib
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from speechbrain.inference.classifiers import EncoderClassifier
        from transformers import Wav2Vec2Processor

        self.torch = torch
        self.fp16_aud = fp16_audeering
        repo, rev = AUDEERING
        self.proc = Wav2Vec2Processor.from_pretrained(repo, revision=rev)
        self.aud = AgeGenderModel.build().from_pretrained(repo, revision=rev).to(DEVICE).eval()
        if fp16_audeering:
            self.aud = self.aud.half()
        r, v = MOORLEE
        self.scaler = joblib.load(hf_hub_download(r, "scaler.pkl", revision=v))  # pickle files from the hub
        self.logreg = joblib.load(hf_hub_download(r, "logreg.pkl", revision=v))
        self.female_col = int(list(self.logreg.classes_).index(1))
        sb_path = snapshot_download(ECAPA_SB[0], revision=ECAPA_SB[1])
        self.spk = EncoderClassifier.from_hparams(source=sb_path, savedir=os.path.join(cache_dir(), "ecapa_sb_attr"), run_opts={"device": DEVICE})
        self.spk.eval()
        lp = snapshot_download(COMMONLANG[0], revision=COMMONLANG[1])
        self.lid = EncoderClassifier.from_hparams(source=lp, savedir=os.path.join(cache_dir(), "lid_commonlanguage"), run_opts={"device": DEVICE})
        self.lid.eval()
        enc = self.lid.hparams.label_encoder
        self.lid_labels = [enc.ind2lab[i] for i in range(len(enc.ind2lab))]
        self.meta = {
            "audeering_age_gender": {
                "checkpoint": f"hf:{repo}@{rev}", "license": "cc-by-nc-sa-4.0 (card; NON-COMMERCIAL, check vs challenge rules)",
                "training_data": "card: fine-tuned from Wav2Vec2-Large-Robust on aGender, Mozilla Common Voice, TIMIT, VoxCeleb2 (first 6 transformer layers trained). "
                "Common Voice languages not stated on the card: Bengali content UNVERIFIED",
                "preprocessing": f"Wav2Vec2Processor normalisation, whole clip (centre {AUD_MAX_SEC} s if longer), batch 1 per exact length, "
                f"{'fp16' if fp16_audeering else 'fp32'}; age = model output x100 (card: 0..1 = 0..100 years)",
                "columns": VOICE_COLUMNS["audeering_age_gender"],
            },
            "moorlee_gender": {
                "checkpoint": f"hf:{MOORLEE[0]}@{MOORLEE[1]} (scaler.pkl, logreg.pkl: sklearn pickles from the hub) + {ECAPA_SB[0]}@{ECAPA_SB[1]}",
                "license": "apache-2.0 (card)",
                "training_data": "card: Google FLEURS en_us, hi_in, ta_in (4,878 clips, speaker-disjoint 70/15/15); ECAPA backbone frozen, VoxCeleb1+2 (speechbrain card). No Bengali.",
                "preprocessing": "whole clip (first 30 s if > 60 s, as predict.py), encode_batch, no embedding normalisation, scaler, logreg predict_proba; p_male = 1 - p_female",
                "columns": VOICE_COLUMNS["moorlee_gender"],
            },
            "commonlanguage_lid": {
                "checkpoint": f"hf:{COMMONLANG[0]}@{COMMONLANG[1]}", "license": "apache-2.0 (card)",
                "training_data": "CommonLanguage (Zenodo 5036977), 45 languages, no Bengali (card lists the 45). Card front matter also lists Urbansound8k in datasets (unverified meaning).",
                "preprocessing": "whole clip, embedding_model output (encode_batch), L2-normalised; padded batches sorted by length with relative lengths",
                "columns": ["embedding"],
            },
            "commonlanguage_lid_probs": {
                "checkpoint": f"hf:{COMMONLANG[0]}@{COMMONLANG[1]}", "license": "apache-2.0 (card)",
                "training_data": "CommonLanguage, 45 languages", "preprocessing": "softmax of classify_batch output",
                "columns": self.lid_labels,
            },
        }

    def _audeering(self, wavs: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        res = np.zeros((len(wavs), 4), np.float32)
        clips = [centre_crop(w, AUD_MAX_SEC * SR) for w in wavs]
        for idx in group_by_length([len(c) for c in clips], 8):
            x = np.stack([self.proc(clips[i], sampling_rate=SR)["input_values"][0] for i in idx]).astype(np.float32)
            xt = torch.from_numpy(x).to(DEVICE)
            if self.fp16_aud:
                xt = xt.half()
            with torch.no_grad():
                _, age, gender = self.aud(xt)
            res[idx, 0] = age.float().cpu().numpy().reshape(-1) * 100.0
            # output order is config.json id2label: 0 female, 1 male, 2 child (the card's example comment
            # says child, female, male; the config and our train-set check show it is wrong)
            res[idx, 1:] = gender.float().cpu().numpy()
        return res

    def _batched_embed(self, clips: list[np.ndarray], fn, size: int = 8, max_padded: int = 8 * 16000 * 30) -> list[np.ndarray]:
        torch = self.torch
        out: list[np.ndarray | None] = [None] * len(clips)
        for idx in sorted_batches([len(c) for c in clips], size, max_padded):
            L = max(len(clips[i]) for i in idx)
            x = np.zeros((len(idx), L), np.float32)
            for k, i in enumerate(idx):
                x[k, : len(clips[i])] = clips[i]
            rel = torch.tensor([len(clips[i]) / L for i in idx], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                r = fn(torch.from_numpy(x).to(DEVICE), rel)
            for k, i in enumerate(idx):
                out[i] = r[k]
        return out  # type: ignore[return-value]

    def _moorlee(self, wavs: list[np.ndarray]) -> np.ndarray:
        clips = [moorlee_crop(w) for w in wavs]
        embs = self._batched_embed(clips, lambda x, rel: self.spk.encode_batch(x, rel).squeeze(1).float().cpu().numpy())
        pf = self.logreg.predict_proba(self.scaler.transform(np.stack(embs)))[:, self.female_col]
        return p_male_from_p_female(pf)

    def _lid(self, wavs: list[np.ndarray]):
        def fn(x, rel):
            emb = self.lid.encode_batch(x, rel)
            out = self.lid.mods.classifier(emb).squeeze(1)
            return np.concatenate([emb.squeeze(1).float().cpu().numpy(), out.float().cpu().numpy()], 1)

        cat = np.stack(self._batched_embed(wavs, fn))
        d = cat.shape[1] - len(self.lid_labels)
        return l2n(cat[:, :d]), probs_from_scores(cat[:, d:])

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        wavs = [np.asarray(it["wav"], np.float32) for it in items]
        out = {"audeering_age_gender": TIMER("audeering", self._audeering, wavs), "moorlee_gender": TIMER("moorlee", self._moorlee, wavs)}
        emb, probs = TIMER("commonlang", self._lid, wavs)
        out["commonlanguage_lid"], out["commonlanguage_lid_probs"] = emb, probs
        return out
