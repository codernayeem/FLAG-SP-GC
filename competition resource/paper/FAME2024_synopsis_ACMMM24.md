# A Synopsis of FAME 2024 Challenge: Associating Faces with Voices in Multilingual Environments

Text extracted from the open-access PDF (the PDF itself is behind a Cloudflare check, so it could not be saved directly).
Source: https://iris.imtlucca.it/retrieve/73feca89-5e74-4337-a709-d28aeda51e70/3664647.3688978.pdf
DOI: https://doi.org/10.1145/3664647.3688978 (ACM MM '24, 2 pages). Retrieved 2026-11-29.

Authors: Muhammad Saad Saeed, Shah Nawaz, Marta Moscati, Rohan Kumar Das, Muhammad Salman Tahir,
Muhammad Zaigham Zaheer, Muhammad Irzam Liaqat, Muhammad Haris Khan, Karthik Nandakumar,
Muhammad Haroon Yousaf, Markus Schedl.

## Abstract

Over half of the world's population is bilingual and people often communicate under multilingual scenarios.
The Face-Voice Association in Multilingual Environments (FAME) 2024 Challenge, held at ACM Multimedia 2024,
focuses on establishing face-voice association to analyze the impact of multiple languages on the verification
process. This report provides a brief summary of the challenge.

## 1 Introduction

Humans can associate the voices and faces of people because the neuro-cognitive pathways for both modalities
share the same structure [4]. Nagrani et al. have leveraged deep learning methods to establish an association
between voices and faces for cross-modal verification and matching tasks [6, 7]. Since then, the task has
received notable research interest [1, 2, 8, 12]. As over half of the world population is bilingual [5], it is
important to investigate the impact of language on face-voice (F-V) association. The FAME Challenge 2024 aims to
study this aspect through a cross-modal verification task.

Figure 1: (Left) F-V association is established with a cross-modal verification task [6]. (Right) The FAME 2024
Challenge extends the task to analyze the impact of multiple languages (English, Hindi).

## 2 The Challenge

The task of the challenge is cross-modal verification, where the goal is to verify whether the audio segment from
multiple languages and a face image belong to the same identity. For this challenge, an "unseen" test set was
curated specifically to evaluate solutions using these samples of MAV-Celeb [9], ensuring that the solutions
proposed by the participants are evaluated on the task while mitigating the risk of exploiting biases. The
challenge underwent two phases: the first phase using the development set, which lasted from April 15, 2024, to
June 14, 2024, with 10 submissions allowed per day for each team with a maximum number of 100 submissions during
that entire phase; and the second phase using the unseen evaluation set, lasting from June 15, 2024, to June 22,
2024, with only five submissions allowed in total.

Baseline Method & Starter Kit: The baseline approach named FOP consists of a two-branch network that takes as
input the embeddings of face and voice. The embeddings for the first branch are obtained using a popular
convolutional neural network pre-trained on a large-scale facial recognition dataset [10]. The embeddings of the
other branch are extracted using an audio encoding network [14] trained using the heard language. The network
utilizes complementary cues available in the embeddings of both modalities to form enriched fused embeddings and
imposes orthogonal constraints on them for learning discriminative joint representation. More information is
available in the prior work on the baseline [11] and the repository: https://github.com/mavceleb/mavceleb_baseline.

Evaluation Plan: Comprehensive details on data, baseline, metrics, submission portal, and rules are provided in [13].

## 3 Winning solutions

The results of the top 3 teams and their comparison to the challenge baseline are reported in Table 1.

HLT uses a data filtering approach to find the keynote speaker in the audio segment [3]. Afterward, it leverages a
two-branch network consisting of modality-specific encoders and a fusion module to learn joint representation. It
achieved the first rank in the FAME 2024 Challenge with an overall EER of 19.9%.

Audio-visual leverages a pre-trained baseline (FOP_frozen) and the FOP_update in a dual-branch structure.
Specifically, it freezes the parameters of the FOP_frozen during training, while the FOP_update is trained from
scratch. It allows the FOP_frozen model to serve as a fixed embedding extractor, while the FOP_update dynamically
complements the output results of the FOP_frozen. FOP_update is trained regularly using augmented face-voice pairs
to enhance its generalization capability and robustness. It achieved the second rank with an overall EER of 20.5%.

Xaiofei leverages supervised cross-contrastive learning to establish associations between faces and voices.
Subsequently, the joint representations are employed in a post-processing phase that incorporates the
chaining-cluster re-score technique to address outliers prevalent in data. It achieved the third rank with an
overall EER of 27.8% (note: Table 1 lists 21.8 for this team; the two numbers disagree in the source).

Table 1: Comparison of baseline method (FOP) and top 3 winning teams on the FAME 2024 evaluation set (V1-EU).

| Method | Configuration | English test EER | Urdu test EER | Overall EER |
|---|---|---:|---:|---:|
| FOP [11] | English train | 29.3 | 37.9 | 33.4 |
| FOP [11] | Urdu train | 40.4 | 25.8 | 33.4 |
| Xaiofei | English train | 28.5 | 33.2 | 21.8 |
| Xaiofei | Urdu train | 28.6 | 20.9 | 21.8 |
| Audio-visual | English train | 17.1 | 28.2 | 20.5 |
| Audio-visual | Urdu train | 18.3 | 18.4 | 20.5 |
| HLT | English train | 21.8 | 27.3 | 19.9 |
| HLT | Urdu train | 15.8 | 14.7 | 19.9 |

## References

1. G. Chen, D. Zhang, T. Liu, X. Du. Local-Global Contrast for Learning Voice-Face Representations. ICIP 2023, 51-55.
2. S. Horiguchi, N. Kanda, K. Nagamatsu. Face-voice matching using cross-modal embeddings. ACM MM 2018, 1011-1019.
3. Y. Jiang, Z. Chen, R. Tao, L. Deng, Y. Qian, H. Li. Prompt-driven target speech diarization. ICASSP 2024, 11086-11090.
4. M. Kamachi, H. Hill, K. Lander, E. Vatikiotis-Bateson. "Putting the face to the voice": Matching identity across modality. Current Biology 13(19), 2003, 1709-1714.
5. J. Mathews. Half of the world is bilingual. What's our problem? Washington Post, 2019.
6. A. Nagrani, S. Albanie, A. Zisserman. Learnable pins: Cross-modal embeddings for person identity. ECCV 2018, 71-88.
7. A. Nagrani, S. Albanie, A. Zisserman. Seeing voices and hearing faces: Cross-modal biometric matching. CVPR 2018, 8427-8436.
8. S. Nawaz, M. K. Janjua, I. Gallo, A. Mahmood, A. Calefati. Deep Latent Space Learning for Cross-modal Mapping of Audio and Visual Signals. DICTA 2019, 1-7.
9. S. Nawaz, M. S. Saeed, P. Morerio, A. Mahmood, I. Gallo, M. H. Yousaf, A. Del Bue. Cross-modal Speaker Verification and Recognition: A Multilingual Perspective. CVPR Workshops 2021, 1682-1691.
10. O. M. Parkhi, A. Vedaldi, A. Zisserman. Deep face recognition. 2015.
11. M. S. Saeed, M. H. Khan, S. Nawaz, M. H. Yousaf, A. Del Bue. Fusion and Orthogonal Projection for Improved Face-Voice Association. ICASSP 2022, 7057-7061.
12. M. S. Saeed, S. Nawaz, M. H. Khan, M. Z. Zaheer, K. Nandakumar, M. H. Yousaf, A. Mahmood. Single-branch network for multimodal training. ICASSP 2023, 1-5.
13. M. S. Saeed et al. Face-voice Association in Multilingual Environments (FAME) Challenge 2024 Evaluation Plan. arXiv:2404.09342, 2024.
14. W. Xie, A. Nagrani, J. S. Chung, A. Zisserman. Utterance-level aggregation for speaker recognition in the wild. ICASSP 2019, 5791-5795.
