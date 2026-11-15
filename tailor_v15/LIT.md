# tailor_v15 P0.10 literature scan (2026-11-13)
- FAME 2026 overview (arXiv 2512.20376): winner 23.99 (Simic et al., shared multimodal embedding space, 2512.04814),
  2nd 24.73 (ImageBind + LoRA fine-tuned on VoxBlink Arabic, 2512.02759), 3rd-5th 33.1-33.5 (RFOP, contrastive gated
  fusion, XM-ALIGN). The overview gives no technique analysis.
- XM-ALIGN (2512.06757): shared identity classifier on both modalities (CE) + MSE face-voice alignment; biggest gain on
  the unheard language (MAV v1 Urdu unheard 37.9 -> 24.6). Our w_proxy (shared AAM classifier) is the closest option;
  CE beat AAM there. -> new code-free row: M + w_proxy (shared classifier, margin 0).
- 2nd place: training on a non-English external language only (Arabic VoxBlink) helped the unheard test language.
  -> supports lanes A3/A4/E3 (non-English late phase / MAV v2 Hindi).
