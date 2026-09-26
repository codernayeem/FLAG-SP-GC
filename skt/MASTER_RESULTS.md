# Master Results Record: Shakhoyat (skt) track, FLAG 2027

Package: `skt/flag/`. Versioned releases: `skt_vN/` (README, configs, submission zip).
Every training and evaluation run, including non-submitted ones, is logged in `docs/RESULTS.md`.
Team-wide submission ledger: `ledger.csv` (`python -m flag.ledger report`).

**Rule:** only CodaBench-verified numbers appear in the Dev columns; others are `_`.

## 1. Official results

| Version | System | Features (face + voice) | Local CV overall | Dev overall | Std_En | Std_Bn | Gen_En | Gen_Bn | Status |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SKT-V1 | FOP reproduction (organiser recipe) | VGGFace fc7 + provided ECAPA | 39.46 (heard) | **39.29** | _ | _ | _ | _ | Verified (p001, direction check) |
| SKT-V2 | Per-track composite, no Tier A | VGGFace fc7 + WeSpeaker r293 | 31.26 | **32.20** | 25.99 | 30.58 | 32.18 | 40.05 | Verified (p003) |
| SKT-V3 | V2 + Tier A scoring (smoothing, list S-norm, per-list centring) | VGGFace fc7 + WeSpeaker r293 | 28.71 | **29.97** | 28.57 | 25.60 | 29.74 | 35.97 | Verified (p005) |
| SKT-V3F | Team fusion: SKT-V3 + Nayeem V3 + V8 (rank average) | mixed | _ | **27.68** | 21.73 | 25.46 | 27.70 | 35.83 | Verified (p006), team best |
| SKT-V4 | V3 + VGG-Face fc6/fc7 fine-tuning (std side) | pool5 + WeSpeaker r293 | 28.34 | _ | _ | _ | _ | _ | Package ready (p007) |
| SKT-V4F | Team fusion: SKT-V4 + Nayeem V3 + V8 | mixed | _ | _ | _ | _ | _ | _ | Package ready (p008) |
| SKT-V3F+N10 | Team fusion: p006 + Nayeem V10 super-blend (rank average) | mixed | _ | 27.78 | 20.83 | 25.75 | 28.31 | 36.24 | Verified (p009); ties p006, ng_en better, gender cells worse |

Team reference (Nayeem, see `nayeem/MASTER_RESULTS.md`): V3 31.06 (24.21 / 29.02 / 31.36 / 39.65), V8 31.10 (25.20 / 28.59 / 31.77 / 38.83).

## 2. Local validation (protocol v2)

5 identity-disjoint folds x 3 fold seeds over the 70 training identities (unseen speakers).
- Std/Gen-En: unseen + heard.
- Std/Gen-Shift: the same trials with degraded voices (telephone, codec, noise, reverb). Proxy for unheard; it predicted dev Bangla about 2-3 points optimistically.
- Std-Seen: held-out segments of training speakers (memorisation check).

Local CV predicted dev closely for SKT-V2: English heard 25.31 vs 25.99.

## 3. Key findings

1. Heads memorise the 70 training identities (seen 1-3% vs unseen 25-37%). Generalisation is the bottleneck, not encoder quality.
2. Face-recognition encoders (ArcFace, AdaFace) are worse than VGGFace fc7 for cross-modal matching; stacking extra encoders hurts.
3. WeSpeaker r293 is the best voice encoder (Std-En 28.95 -> 25.86 vs provided ECAPA).
4. Gender trade-off: a gender adversary helps gender lists (Gen-En 34.2) and costs about 7 points on standard lists, so each track gets its own system.
5. Scoring: AS-norm (train cohort) + gender-mismatch penalty give about 1.5 points over cosine.
6. Ensembling our own heads gives nothing (too correlated).
