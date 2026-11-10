"""Voice age/gender backbones as embeddings (pass `vgen`, added 2026-10-07 for tailor_v2 option 1).

Phase 3 found the voice side carries less age information than the face side. The audeering
wav2vec2 age/gender models were trained for exactly that, so their pooled hidden states are tried
as an extra voice block.

  aud6_hidden        (B, 1024)  audeering 6-layer model: mean over time of the last hidden state
                                (the vector its age and gender heads read)
  aud24_hidden       (B, 1024)  audeering 24-layer model: the same
  aud24_l12          (B, 1024)  audeering 24-layer model: mean over time of transformer layer 12
  aud24_age_gender   (B, 4)     audeering 24-layer heads [age_years, p_female, p_male, p_child]

Input handling is the one of the existing `audeering_age_gender` attribute (tailor.attributes):
whole clip (centre 30 s if longer), Wav2Vec2Processor normalisation per clip. Unlike that attribute,
clips are batched by sorted length, zero-padded with an attention mask, and pooled over valid frames
only (feat_extract_norm is 'layer', so the mask is honoured), fp16.
"""

from __future__ import annotations

import numpy as np

from tailor.attributes import AUD_MAX_SEC, AUDEERING, SR, AgeGenderModel, centre_crop
from tailor.encoders import DEVICE, TIMER, l2n, sorted_batches

AUDEERING24 = ("audeering/wav2vec2-large-robust-24-ft-age-gender", "bad2737f529168bc3d3fcd97edfaba9583c7d36d")
LAYER_MID = 12
VGEN_OUTPUTS = ("aud6_hidden", "aud24_hidden", "aud24_l12", "aud24_age_gender")


class VoiceGeneralGPU:
    def __init__(self):
        import torch
        from transformers import Wav2Vec2Processor

        self.torch = torch
        self.batch, self.max_padded = 16, 16 * SR * 12  # sorted by length, zero-padded, attention mask
        cls = AgeGenderModel.build()
        self.proc = Wav2Vec2Processor.from_pretrained(AUDEERING[0], revision=AUDEERING[1])
        self.m6 = cls.from_pretrained(AUDEERING[0], revision=AUDEERING[1]).to(DEVICE).eval().half()
        self.m24 = cls.from_pretrained(AUDEERING24[0], revision=AUDEERING24[1]).to(DEVICE).eval().half()
        common = {
            "license": "cc-by-nc-sa-4.0 (card; non-commercial)",
            "training_data": "card: fine-tuned from facebook/wav2vec2-large-robust on aGender, Mozilla Common Voice "
            "(German subset per arXiv 2306.16962), TIMIT, VoxCeleb2",
            "preprocessing": f"Wav2Vec2Processor normalisation, whole clip (centre {AUD_MAX_SEC} s if longer), "
            "length-sorted padded batches with attention mask, masked mean pooling, fp16; embeddings L2-normalised",
        }
        self.meta = {
            "aud6_hidden": {**common, "checkpoint": f"hf:{AUDEERING[0]}@{AUDEERING[1]}",
                            "pooling": "mean over time of the last hidden state (input of the age/gender heads)"},
            "aud24_hidden": {**common, "checkpoint": f"hf:{AUDEERING24[0]}@{AUDEERING24[1]}",
                             "pooling": "mean over time of the last hidden state (input of the age/gender heads)"},
            "aud24_l12": {**common, "checkpoint": f"hf:{AUDEERING24[0]}@{AUDEERING24[1]}",
                          "pooling": f"mean over time of hidden_states[{LAYER_MID}]"},
            "aud24_age_gender": {**common, "checkpoint": f"hf:{AUDEERING24[0]}@{AUDEERING24[1]}",
                                 "preprocessing": common["preprocessing"].replace("; embeddings L2-normalised", "")
                                 + "; age = model output x100",
                                 "columns": ["age_years", "p_female", "p_male", "p_child"]},
        }

    def _forward(self, xt, mask, lens):
        """Masked mean pooling over the valid frames of each (zero-padded) clip."""
        torch = self.torch
        flen = self.m24._get_feat_extract_output_lengths(lens)
        T = None

        def pool(h):
            nonlocal T
            T = h.shape[1]
            m = (torch.arange(T, device=DEVICE)[None, :] < flen[:, None]).to(h.dtype)[..., None]
            return (h.float() * m).sum(1) / m.sum(1).float()

        h6 = pool(self.m6.wav2vec2(xt, attention_mask=mask)[0])
        hs = self.m24.wav2vec2(xt, attention_mask=mask, output_hidden_states=True).hidden_states
        h24 = pool(hs[-1])
        mid = pool(hs[LAYER_MID])
        hh = h24.half()
        return h6, h24, mid, self.m24.age(hh), torch.softmax(self.m24.gender(hh), dim=1)

    def _run(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        torch = self.torch
        n = len(wavs)
        out = {"aud6_hidden": np.zeros((n, 1024), np.float32), "aud24_hidden": np.zeros((n, 1024), np.float32),
               "aud24_l12": np.zeros((n, 1024), np.float32), "aud24_age_gender": np.zeros((n, 4), np.float32)}
        clips = [self.proc(centre_crop(w, AUD_MAX_SEC * SR), sampling_rate=SR)["input_values"][0].astype(np.float32)
                 for w in wavs]
        for idx in sorted_batches([len(c) for c in clips], self.batch, self.max_padded):
            L = max(len(clips[i]) for i in idx)
            x = np.zeros((len(idx), L), np.float32)
            mask = np.zeros((len(idx), L), np.int64)
            for k, i in enumerate(idx):
                x[k, : len(clips[i])] = clips[i]
                mask[k, : len(clips[i])] = 1
            lens = torch.tensor([len(clips[i]) for i in idx], device=DEVICE)
            with torch.no_grad():
                h6, h24, mid, age, gender = self._forward(torch.from_numpy(x).to(DEVICE).half(),
                                                          torch.from_numpy(mask).to(DEVICE), lens)
            out["aud6_hidden"][idx] = h6.cpu().numpy()
            out["aud24_hidden"][idx] = h24.cpu().numpy()
            out["aud24_l12"][idx] = mid.cpu().numpy()
            out["aud24_age_gender"][idx, 0] = age.float().cpu().numpy().reshape(-1) * 100.0
            out["aud24_age_gender"][idx, 1:] = gender.float().cpu().numpy()  # config id2label: female, male, child
        for k in ("aud6_hidden", "aud24_hidden", "aud24_l12"):
            out[k] = l2n(out[k])
        return out

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        return TIMER("audeering_gen", self._run, [np.asarray(it["wav"], np.float32) for it in items])


LAYERS = (6, 9, 15, 18)
VGEN2_OUTPUTS = tuple(f"aud24_l{k}" for k in LAYERS)


class VoiceLayersGPU(VoiceGeneralGPU):
    """Pass `vgen2` (2026-10-08): more transformer layers of the 24-layer model (layer 12 beat the last layer in
    tailor_v2 phase 4). Same input handling and masked mean pooling as `vgen`; the 6-layer model is not loaded."""

    def __init__(self):
        import torch
        from transformers import Wav2Vec2Processor

        self.torch = torch
        self.batch, self.max_padded = 16, 16 * SR * 12
        cls = AgeGenderModel.build()
        self.proc = Wav2Vec2Processor.from_pretrained(AUDEERING[0], revision=AUDEERING[1])
        self.m24 = cls.from_pretrained(AUDEERING24[0], revision=AUDEERING24[1]).to(DEVICE).eval().half()
        common = {
            "license": "cc-by-nc-sa-4.0 (card; non-commercial)",
            "training_data": "card: fine-tuned from facebook/wav2vec2-large-robust on aGender, Mozilla Common Voice "
            "(German subset per arXiv 2306.16962), TIMIT, VoxCeleb2",
            "preprocessing": f"Wav2Vec2Processor normalisation, whole clip (centre {AUD_MAX_SEC} s if longer), "
            "length-sorted padded batches with attention mask, masked mean pooling, fp16; embeddings L2-normalised",
            "checkpoint": f"hf:{AUDEERING24[0]}@{AUDEERING24[1]}",
        }
        self.meta = {f"aud24_l{k}": {**common, "pooling": f"mean over time of hidden_states[{k}]"} for k in LAYERS}

    def _run(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        torch = self.torch
        n = len(wavs)
        out = {f"aud24_l{k}": np.zeros((n, 1024), np.float32) for k in LAYERS}
        clips = [self.proc(centre_crop(w, AUD_MAX_SEC * SR), sampling_rate=SR)["input_values"][0].astype(np.float32)
                 for w in wavs]
        for idx in sorted_batches([len(c) for c in clips], self.batch, self.max_padded):
            L = max(len(clips[i]) for i in idx)
            x = np.zeros((len(idx), L), np.float32)
            mask = np.zeros((len(idx), L), np.int64)
            for k, i in enumerate(idx):
                x[k, : len(clips[i])] = clips[i]
                mask[k, : len(clips[i])] = 1
            lens = torch.tensor([len(clips[i]) for i in idx], device=DEVICE)
            with torch.no_grad():
                xt, mt = torch.from_numpy(x).to(DEVICE).half(), torch.from_numpy(mask).to(DEVICE)
                hs = self.m24.wav2vec2(xt, attention_mask=mt, output_hidden_states=True).hidden_states
                flen = self.m24._get_feat_extract_output_lengths(lens)
                for k in LAYERS:
                    h = hs[k]
                    m = (torch.arange(h.shape[1], device=DEVICE)[None, :] < flen[:, None]).to(h.dtype)[..., None]
                    out[f"aud24_l{k}"][idx] = ((h.float() * m).sum(1) / m.sum(1).float()).cpu().numpy()
        return {k: l2n(v) for k, v in out.items()}

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        return TIMER("audeering_layers", self._run, [np.asarray(it["wav"], np.float32) for it in items])


AUDEMO = ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "6eba34a2485ea31cb03600241787c3a5edab8626")
EMO_LAYERS = (6, 12)
VGEN7_OUTPUTS = tuple(f"audemo_l{k}" for k in EMO_LAYERS)


class VoiceEmotionGPU(VoiceLayersGPU):
    """Pass `vgen7` (2026-11-10, tailor_v12 step 3): the audeering dimensional emotion model (wav2vec2-large-robust
    pruned to 12 layers, fine-tuned on MSP-Podcast v1.7 (English) for arousal / dominance / valence; same pretrained
    base as the age/gender models). Layers 6 (middle) and 12 (last, the input of its regression head), same input
    handling and masked mean pooling as `vgen2`. Only the wav2vec2 backbone is loaded (the regression head is not
    needed)."""

    def __init__(self):
        import torch
        from transformers import Wav2Vec2Model, Wav2Vec2Processor

        self.torch = torch
        self.batch, self.max_padded = 16, 16 * SR * 12
        self.proc = Wav2Vec2Processor.from_pretrained(AUDEMO[0], revision=AUDEMO[1])
        self.backbone = Wav2Vec2Model.from_pretrained(AUDEMO[0], revision=AUDEMO[1]).to(DEVICE).eval().half()
        assert self.backbone.config.num_hidden_layers == 12, self.backbone.config.num_hidden_layers
        common = {
            "license": "cc-by-nc-sa-4.0 (card; research only, non-commercial)",
            "training_data": "card: fine-tuned from facebook/wav2vec2-large-robust (Libri-Light, CommonVoice, "
            "Switchboard, Fisher) on MSP-Podcast v1.7 (English); pruned 24 -> 12 layers before fine-tuning",
            "preprocessing": f"Wav2Vec2Processor normalisation, whole clip (centre {AUD_MAX_SEC} s if longer), "
            "length-sorted padded batches with attention mask, masked mean pooling, fp16; embeddings L2-normalised",
            "checkpoint": f"hf:{AUDEMO[0]}@{AUDEMO[1]}",
        }
        self.meta = {f"audemo_l{k}": {**common, "pooling": f"mean over time of hidden_states[{k}]"} for k in EMO_LAYERS}

    def _run(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        torch = self.torch
        n = len(wavs)
        out = {f"audemo_l{k}": np.zeros((n, 1024), np.float32) for k in EMO_LAYERS}
        clips = [self.proc(centre_crop(w, AUD_MAX_SEC * SR), sampling_rate=SR)["input_values"][0].astype(np.float32)
                 for w in wavs]
        for idx in sorted_batches([len(c) for c in clips], self.batch, self.max_padded):
            L = max(len(clips[i]) for i in idx)
            x = np.zeros((len(idx), L), np.float32)
            mask = np.zeros((len(idx), L), np.int64)
            for k, i in enumerate(idx):
                x[k, : len(clips[i])] = clips[i]
                mask[k, : len(clips[i])] = 1
            lens = torch.tensor([len(clips[i]) for i in idx], device=DEVICE)
            with torch.no_grad():
                xt, mt = torch.from_numpy(x).to(DEVICE).half(), torch.from_numpy(mask).to(DEVICE)
                hs = self.backbone(xt, attention_mask=mt, output_hidden_states=True).hidden_states
                flen = self.backbone._get_feat_extract_output_lengths(lens)
                for k in EMO_LAYERS:
                    h = hs[k]
                    m = (torch.arange(h.shape[1], device=DEVICE)[None, :] < flen[:, None]).to(h.dtype)[..., None]
                    out[f"audemo_l{k}"][idx] = ((h.float() * m).sum(1) / m.sum(1).float()).cpu().numpy()
        return {k: l2n(v) for k, v in out.items()}

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        return TIMER("audeering_emotion", self._run, [np.asarray(it["wav"], np.float32) for it in items])
