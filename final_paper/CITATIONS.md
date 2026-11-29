# Citation audit (main.tex, 2026-11-29)

30 references. Folder = `competition resource/paper/` (given for analysis, not as a citation list).
Venues checked on 2026-11-29 against arXiv, IEEE Xplore, ACM DL, NeurIPS proceedings or the authors' official
citation.

## A. Required: things the system uses or is compared with (19)

| Key | Why | Source | Venue (verified) |
|---|---|---|---|
| moscati2026flag | the challenge, protocol, FOP numbers | folder | arXiv:2609.17913 |
| saeed2022fop | baseline | folder | ICASSP 2022 |
| nawaz2021mavceleb | MAV-Celeb training data | folder | CVPR Workshops 2021 |
| schroff2015facenet | face encoder | external | CVPR 2015 |
| deng2019arcface | face encoder | external | CVPR 2019 |
| zheng2022farl | face encoder | external | CVPR 2022 |
| cherti2023openclip | face encoder (OpenCLIP H/14) | external | CVPR 2023 |
| bolya2025perception | face encoder (PE-Core) | external | NeurIPS 2025 (was arXiv; fixed) |
| chuang2025metaclip2 | face encoder (MetaCLIP 2) | external | NeurIPS 2025 (was arXiv; fixed) |
| wang2023wespeaker | voice encoders (ResNet-293/34) | external | ICASSP 2023 |
| desplanques2020ecapa | voice encoder | external | Interspeech 2020 |
| lin2024voxblink2 | VoxBlink2 data + SimAM-ResNet-100 | external | Interspeech 2024 |
| burkhardt2023agegender | wav2vec2 age-gender (embeddings, voice attributes) | external | 15th ITG Conf. Speech Communication 2023 |
| wagner2023emotion | wav2vec2 emotion embedding | external | IEEE TPAMI 2023 |
| kuprashevich2023mivolo | face attributes | external | arXiv:2307.04616 |
| nagrani2017voxceleb | VoxCeleb1 test data | external | Interspeech 2017 |
| chung2018voxceleb2 | VoxCeleb2 data | external | Interspeech 2018 |
| valk2021voxlingua107 | Bengali filtering (language ID) | external | IEEE SLT 2021 |
| khosla2020supcon | training loss | external | NeurIPS 2020 |

## B. Context (11)

| Key | Why | Source | Venue (verified) |
|---|---|---|---|
| kamachi2003putting | humans match faces and voices (opening; cited by every FAME/FLAG paper) | external | Current Biology 2003 |
| nagrani2018seeing | task origin | external | CVPR 2018 |
| saeed2024fame | FAME 2024 (Urdu unheard) | folder | ACM MM 2024 |
| moscati2026fame | FAME 2026 (German unheard) | folder | ICASSP 2026 |
| tao2024mfvksd | FAME 2024 winner | folder | ACM MM 2024 |
| tang2024robust | age/gender agreement used on scores (closest to our cues) | folder | ACM MM 2024 (was arXiv; fixed) |
| simic2025shared | FAME 2026 winner, closest system (frozen encoders + age-gender) | folder | ICASSP 2026 (was arXiv; fixed) |
| farhadipour2025towards | non-target-language external data | folder | ICASSP 2026 (was arXiv; fixed) |
| hannan2025rfop | fusion-network line of work | folder | ICASSP 2026 (was arXiv; fixed) |
| fang2025xmalign | fusion/alignment line of work | folder | ICASSP 2026, pp. 21760-21762 (was arXiv; fixed) |
| moscati2026maxsep | recent organiser method on the task | external (FLAG plan ref.) | ICASSP 2026 |

## Removed

- nagrani2018pins (second Nagrani paper; one is enough), hannan2025paeff (fourth fusion-method citation).
- Earlier cuts: guo2022scrfd, silero2024vad, loshchilov2019adamw (implementation details), horiguchi2018face,
  nawaz2019deep, saeed2023single, chen2024chaining, radford2021clip (not needed by the text).
- Folder items not cited: FAME 2024 and 2026 evaluation plans (the FLAG plan covers the protocol), Chen et al. 2024
  (chaining-cluster post-processing, transductive, not used).

Further cut options if space is needed: moscati2026maxsep, hannan2025rfop or fang2025xmalign (keep FOP as the
representative of fusion methods), kamachi2003putting.
