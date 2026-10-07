# probes

Linear probes on frozen embeddings: trained on training-identity rows, scored on held-out identities (CV v3). Age targets: MiVOLO face age / audeering voice age (predicted, not true age).

|    | modality   | encoder          |   dim |   gender acc % |   age MAE (y) |   age r |   identity EER % |
|---:|:-----------|:-----------------|------:|---------------:|--------------:|--------:|-----------------:|
|  0 | face       | facenet          |   512 |           87.5 |           4.6 |   0.886 |              3.8 |
|  1 | face       | arcface_r100     |   512 |           98.4 |           6.7 |   0.761 |              2.5 |
|  2 | face       | vggface_fc7      |  4096 |           98.3 |           3.5 |   0.933 |              7   |
|  3 | face       | clip_vitl14      |   768 |           99.7 |           3.1 |   0.944 |              8   |
|  4 | face       | clip_vith14      |  1024 |           99.7 |           2.8 |   0.956 |              6.2 |
|  5 | face       | farl_b16         |   512 |           99.6 |           3.2 |   0.944 |              8.5 |
|  6 | face       | senet50_vggface2 |  2048 |           98.9 |           3   |   0.951 |              3.7 |
|  7 | face       | siglip2_so400m   |  1152 |           99.5 |           3.2 |   0.944 |             12.6 |
|  8 | face       | dinov2_vitl14    |  1024 |           99.5 |           3.9 |   0.917 |             28.9 |
|  9 | face       | adaface_ir101    |   512 |           83   |           8.6 |   0.533 |              2.9 |
| 10 | voice      | wespeaker_r293   |   256 |           96.4 |           5.6 |   0.867 |              2.3 |
| 11 | voice      | wespeaker_r34    |   256 |           96.5 |           5.4 |   0.873 |              3.4 |
| 12 | voice      | ecapa_sb         |   192 |           82.9 |           6.5 |   0.82  |              2.8 |
| 13 | voice      | ecapa_org        |   192 |           91.8 |           5.5 |   0.873 |              3.2 |
| 14 | voice      | wavlm_sv         |   512 |           98.5 |           6.5 |   0.825 |             12.8 |
