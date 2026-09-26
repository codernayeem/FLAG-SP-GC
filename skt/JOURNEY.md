# FLAG 2027: Shakhoyat (skt) engineering journey

Details per run: `docs/RESULTS.md`. Day logs: `docs/log/`. Rules and state: `CLAUDE.md`.

## Chapter 1: Infrastructure (P00-P02)
- A data index keyed by file sha1 (dev lists keep separate copies of shared files), a replica of the official EER scorer, and a submission writer where the score sign is applied in exactly one place.
- Kaggle tooling: private code, data and feature datasets; job push, pull and resume. The laptop has 7.4 GB RAM, so all training runs on Kaggle.
- Day-1 direction check (SKT-V1): raw distances 39.29 vs negated 60.71, so lower = same person.

## Chapter 2: Features (P03-P04)
- Faces: SCRFD detection plus 5-point alignment, then ArcFace r50/r100, AdaFace IR-101 and insightface gender/age. Fallback rate 0.1-0.6%.
- Voices: Silero VAD with 3 s windows, then WeSpeaker r293/r34, SpeechBrain ECAPA and WavLM-SV.
- Bugs fixed on the way: onnxruntime-gpu 1.30 needs CUDA 13, so ORT silently ran on CPU (pinned 1.26); GPU out-of-memory on 80 s clips (windows are now chunked).

## Chapter 3: Validation protocol v2
- Unseen speakers only, 3 fold seeds pooled, identity bootstrap.
- A degraded-audio proxy for unheard, and a seen-speaker memorisation check.
- A master results table that every run writes into.

## Chapter 4: Training batches 1-6 (Kaggle CPU)
- b1: VGGFace beats ArcFace/AdaFace for cross-modal matching.
- b2: WeSpeaker r293 helps; a linear head is best.
- b3-b4: a gender adversary helps gender lists, so we use per-track systems.
- b5: scoring pipeline.
- b6: fusion of our own heads gives nothing.
- Result: SKT-V2, local 31.26, **dev 32.20** (p003).

## Chapter 5: Next (SKT-V3+)
- **Tier A** (enabled by user decision; the teammate's V3 already uses it): within-list same-modality smoothing, per-list centring, list-cohort S-norm.
- **Team fusion** of SKT-V2 with Nayeem V3/V8 (different architectures, so fusion can help).
- **External identities** (MAV-Celeb v1/v3) and **partial encoder fine-tuning** (VGGFace fc6/fc7, ECAPA head).
- Not used for decisions: the teammate's estimated dev labels (`dev_estimated_ground_truth*`). They are built from our own submissions (circular: V3 estimated 19.5 vs real 31.1) and from face-voice cluster co-occurrence in the test lists (our Tier B).
