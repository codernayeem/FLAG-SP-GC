# probes_wespeaker_r293_wespeaker_r34_ecapa_sb_aud6_hidden_aud24_hidden_aud24_l12

Linear probes on frozen embeddings: trained on training-identity rows, scored on held-out identities (CV v3). Age targets: MiVOLO face age / audeering voice age (predicted, not true age).

|    | modality   | encoder        |   dim |   gender acc % |   age MAE (y) |   age r |   id face-age r |   identity EER % |
|---:|:-----------|:---------------|------:|---------------:|--------------:|--------:|----------------:|-----------------:|
|  0 | voice      | wespeaker_r293 |   256 |           93.9 |           6.7 |   0.772 |           0.776 |              6.2 |
|  1 | voice      | wespeaker_r34  |   256 |           92.6 |           6.5 |   0.791 |           0.739 |              6.4 |
|  2 | voice      | ecapa_sb       |   192 |           85.5 |           7   |   0.746 |           0.645 |              6.7 |
|  3 | voice      | aud6_hidden    |  1024 |           97.6 |           1.4 |   0.992 |           0.753 |             22.5 |
|  4 | voice      | aud24_hidden   |  1024 |           97.6 |           3.3 |   0.951 |           0.77  |             24.4 |
|  5 | voice      | aud24_l12      |  1024 |           97.7 |           3.4 |   0.948 |           0.771 |             20   |
