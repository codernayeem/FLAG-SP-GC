# FLAG 2027 Challenge — Face-voice Association across LAnguages and Gender

Source: [FLAG 2027 Competition Page](https://mavceleb.github.io/dataset/competition.html?utm_source=chatgpt.com) ([MavCeleb][1])

## Overview

The **Face-voice Association across LAnguages and Gender (FLAG) 2027 Challenge** evaluates face-voice association systems under multilingual and gender-controlled conditions.

The challenge focuses on whether a system can determine if a given **face and voice belong to the same person**, particularly when:

* The person speaks different languages.
* Gender cannot be exploited as an identity shortcut.
* Train and test speakers are disjoint.

FLAG 2027 builds on the previous **FAME 2024** and **FAME 2026** Grand Challenges and is supported by the **IEEE Signal Processing Society Challenge Program**. ([MavCeleb][1])

---

# Timeline

> **Tentative — dates may be updated.**

| Phase              | Dates                    | Details                                                    |
| ------------------ | ------------------------ | ---------------------------------------------------------- |
| Registration       | **15 Sep – 15 Oct 2026** | Register team                                              |
| Progress Phase     | **15 Sep – 10 Nov 2026** | Training/development data, features and baseline available |
| Evaluation Phase   | **11 Nov – 18 Nov 2026** | Evaluation inputs released without labels                  |
| Challenge Results  | **23 Nov 2026**          | Final rankings announced                                   |
| System Description | **27 Nov 2026**          | 2-page ICASSP-format system description + code             |
| Challenge Paper    | **10 Dec 2026**          | Challenge paper submission                                 |

During the **Progress Phase**, teams can make up to **150 submissions**, with a maximum of **15 per day**.

During the **Evaluation Phase**, teams are limited to **15 submissions**. ([MavCeleb][1])

---

# Evaluation Tracks

## 1. Language Impact

The task is a **cross-modal verification problem**:

> Given a face and a voice, determine whether they belong to the same identity.

The dataset follows an **unseen-unheard configuration**:

* Train and test speakers are disjoint.
* Each video contains one language.
* Every speaker appears in videos in at least two languages.
* Evaluation includes:

  * **Heard language** — available during training.
  * **Unheard language** — unavailable during training.

The purpose is to measure whether a model can associate a person's voice with their face even when the person speaks a different language. ([MavCeleb][1])

---

## 2. Gender Impact

This track evaluates **gender-controlled face-voice verification**.

For a positive sample, negative samples are restricted to speakers having the **same gender**.

Therefore, a model cannot simply exploit gender differences between positive and negative pairs.

The goal is to test whether the system learns genuine **identity-specific face-voice associations**. ([MavCeleb][1])

---

# Dataset — MAV-Celeb v4

FLAG 2027 introduces a new **English–Bengali split** of MAV-Celeb.

### Dataset statistics

| Statistic |          Value |
| --------- | -------------: |
| Speakers  |        **100** |
| Languages |          **2** |
| Videos    |        **557** |
| Speech    | **71.5 hours** |

The two languages are:

* English
* Bengali

The dataset also provides **language and gender annotations**. ([MavCeleb][1])

---

## English–Bengali Dataset Statistics

| Statistic                   | Bengali | English |
| --------------------------- | ------: | ------: |
| Celebrities                 |     100 |     100 |
| Male celebrities            |      57 |      57 |
| Female celebrities          |      43 |      43 |
| Videos                      |     301 |     256 |
| Hours                       |    41.6 |    29.9 |
| Utterances                  |  32,341 |  22,823 |
| Avg. videos / celebrity     |     3.0 |     2.6 |
| Avg. utterances / celebrity |   323.4 |   228.2 |
| Avg. utterance length       |   4.6 s |   4.7 s |

([MavCeleb][1])

---

# Data Collection

The audio-visual samples come from **YouTube videos** featuring celebrities in:

* Interviews
* Talk shows
* Television debates

The data contains real-world variations such as:

* Different poses
* Motion blur
* Background clutter
* Different video quality
* Occlusion
* Lighting variations
* Acoustic noise
* Background speech
* Music
* Overlapping speech
* Compression artifacts

Face-voice pairs are created by sampling **one video frame per second of active speech**, paired with the corresponding audio segment. ([MavCeleb][1])

---

# Dataset Access

The official download folder contains:

* Training set
* Development set
* Raw files
* Pre-extracted audio-visual features

There is also a separate metadata file containing **gender annotations for the training set**. ([MavCeleb][1])

### MAV-Celeb v4

* **Training/development + raw data + pre-extracted features:** official Google Drive
* **Training gender metadata:** separate Google Drive file

The page provides the download links under the **Access** section. ([MavCeleb][1])

---

# Directory Structure

## Training Set

```text
train_set/
├── features/
│   ├── faces/
│   │   └── train_English_faces.csv
│   │       # 6,485 rows × 4,097 cols
│   │       # 4,096-d face embedding + class label
│   │
│   └── voices/
│       └── train_English_voices.csv
│           # 6,485 rows × 193 cols
│           # 192-d voice embedding + class label
│
└── train_set/
    ├── train_English.txt
    │   # 6,485 lines, file list with labels
    │
    ├── faces/
    │   └── English/
    │       ├── id001/
    │       │   ├── 00036.jpg
    │       │   ├── 00056.jpg
    │       │   └── ...
    │       ├── id002/
    │       └── ... id070/
    │           # 70 identities
    │           # 6,485 JPG files
    │
    └── voices/
        └── English/
            ├── id001/
            │   ├── 00036.wav
            │   ├── 00056.wav
            │   └── ...
            ├── id002/
            └── ... id070/
                # 70 identities
                # 6,485 WAV files
```

([MavCeleb][1])

---

# Development Set

```text
dev_set/
├── gender/
│   ├── English_test.txt
│   │   # 982 lines
│   │
│   ├── Bangla_test.txt
│   │   # 1,468 lines
│   │
│   ├── features/
│   │   ├── English_test_faces.csv
│   │   │   # 982 × 4,096
│   │   ├── English_test_voices.csv
│   │   │   # 982 × 192
│   │   ├── Bangla_test_faces.csv
│   │   │   # 1,468 × 4,096
│   │   └── Bangla_test_voices.csv
│   │       # 1,468 × 192
│   │
│   ├── English_test/
│   │   ├── faces/
│   │   │   └── 00000.jpg ... 982 files
│   │   └── voices/
│   │       └── 00000.wav ... 982 files
│   │
│   └── Bangla_test/
│       ├── faces/
│       │   └── 00000.jpg ... 1,468 files
│       └── voices/
│           └── 00000.wav ... 1,468 files
│
└── no_gender/
    ├── English_test.txt
    │   # 1,008 lines
    │
    ├── Bangla_test.txt
    │   # 1,406 lines
    │
    ├── features/
    │   ├── English_test_faces.csv
    │   │   # 1,008 × 4,096
    │   ├── English_test_voices.csv
    │   │   # 1,008 × 192
    │   ├── Bangla_test_faces.csv
    │   │   # 1,406 × 4,096
    │   └── Bangla_test_voices.csv
    │       # 1,406 × 192
    │
    ├── English_test/
    │   ├── faces/
    │   │   └── 1,008 files
    │   └── voices/
    │       └── 1,008 files
    │
    └── Bangla_test/
        ├── faces/
        │   └── 1,406 files
        └── voices/
            └── 1,406 files
```

([MavCeleb][1])

---

# Baseline Model

The challenge provides a pretrained baseline called:

**Fusion and Orthogonal Projection (FOP)**

It consists of two branches:

```text
Face Image
    ↓
Face Encoder
    ↓
Face Embedding
    │
    ├──────────────┐
                   ↓
              Multimodal
               Network
                   ↑
    ┌──────────────┘
    │
Voice Audio
    ↓
Voice Encoder
    ↓
Voice Embedding
```

The baseline:

* Uses a face recognition encoder.
* Uses a speaker-recognition audio encoder.
* Combines face and voice embeddings.
* Uses an orthogonality-based objective to distinguish different speakers. ([MavCeleb][1])

---

# Baseline Results

**Metric: EER (%) — lower is better.**

| Method | Phase | Configuration | Standard English | Standard Bengali | Gender-Constrained English | Gender-Constrained Bengali | Overall |
| ------ | ----- | ------------- | ---------------: | ---------------: | -------------------------: | -------------------------: | ------: |
| FOP    | Dev   | English train |            32.54 |            38.12 |                      32.99 |                      44.01 |   36.92 |
| FOP    | Eval  | English train |            29.10 |            32.90 |                      39.40 |                      39.90 |   35.32 |

The baseline shows degradation when moving to the unheard language and when applying gender-controlled evaluation. ([MavCeleb][1])

---

# Evaluation Metric

## Equal Error Rate — EER

The primary evaluation metric is **Equal Error Rate (EER)**.

EER is the operating point where:

```text
False Acceptance Rate (FAR)
            =
False Rejection Rate (FRR)
```

A **lower EER indicates better performance**.

The system outputs a confidence score for each face-voice pair. The evaluation determines the EER from these scores. ([MavCeleb][1])

---

# Four Evaluation Conditions

Each submission is evaluated in four conditions:

|                        | English — Heard | Bengali — Unheard |
| ---------------------- | --------------: | ----------------: |
| **Standard**           |            EER₁ |              EER₂ |
| **Gender-Constrained** |            EER₃ |              EER₄ |

The overall score is:

```text
Overall Score =
(EER₁ + EER₂ + EER₃ + EER₄) / 4
```

Lower overall EER is better. ([MavCeleb][1])

---

# Why EER?

### Comparable across systems

EER does not require different systems to produce scores on the same numerical scale.

### Threshold-independent

Unlike accuracy or precision, EER does not depend on a fixed classification threshold.

### Consistent with previous challenges

The same metric was used in the **FAME 2024** and **FAME 2026** Grand Challenges. ([MavCeleb][1])

---

# Submission

Submissions are made through **CodaBench**.

[FLAG 2027 on CodaBench](https://www.codabench.org/?utm_source=chatgpt.com)

The submission consists of confidence scores for the provided face-voice pairs.

---

## Test Pair Files

Each `.txt` file contains:

```text
<pair_id> <audio_path> <face_path>
```

Example:

```text
ljAnhn41 English_test/voices/00000.wav English_test/faces/00000.jpg
neHzLCeC English_test/voices/00001.wav English_test/faces/00001.jpg
```

Ground truth contains:

```text
<pair_id> <label>
```

where:

```text
1 = same speaker
0 = different speakers
```

Ground truth is hidden during the challenge evaluation. ([MavCeleb][1])

---

# Score Files

For every pair, the system produces:

```text
<pair_id> <confidence_score>
```

Example:

```text
ljAnhn41 1.162691
neHzLCeC 1.235319
```

The scores don't need to be in a particular range. Their **relative ordering** is what matters for EER calculation. ([MavCeleb][1])

---

# Submission ZIP Structure

The final archive should look like:

```text
submission.zip
├── no_gender/
│   ├── sub_score_v4_English_heard.txt
│   └── sub_score_v4_Bangla_unheard.txt
│
└── gender/
    ├── sub_score_v4_English_heard.txt
    └── sub_score_v4_Bangla_unheard.txt
```

Create it using:

```bash
zip -r submission.zip no_gender gender
```

([MavCeleb][1])

---

# Submission Limits

### Progress Phase

```text
Total: 150 submissions
Maximum: 15 submissions/day
```

### Evaluation Phase

```text
Total: 15 submissions
```

([MavCeleb][1])

---

# Rules for System Development

The challenge permits:

* Pretrained face encoders.
* Pretrained voice encoders.

Participants must submit:

1. A **2-page system description** using the ICASSP template.
2. A link to a **working version of the system**, e.g. GitHub.

Failure to provide the required system description or code can result in disqualification. ([MavCeleb][1])

---

# Research Ethics

Participants agree to:

* Use the dataset **only for research within the challenge**.
* Not use the data commercially.
* Not use it for surveillance.
* Not use it to identify people in the real world.
* Not redistribute or re-host the raw data or pre-extracted features.
* Not search for additional personal information about dataset subjects.
* Not link dataset subjects to external data sources.
* Report performance across languages and genders.
* Report limitations and potential biases.
* Honestly report additional data or pretrained models used.
* Not manually label test data.

Violations can result in disqualification. ([MavCeleb][1])

---

# Registration

Participation is open to:

* Academia
* Industry

There is **no registration fee**.

Registration closes:

**15 October 2026**

One team member registers on behalf of the team. ([MavCeleb][1])

---

# Participation Workflow

```text
1. Register Team
       ↓
2. Access Dataset
       ↓
3. Download Training/Development Data
       ↓
4. Train / Develop Model
       ↓
5. Submit to CodaBench
       ↓
6. Compare EER
       ↓
7. Evaluation Phase
       ↓
8. Submit System Description
       ↓
9. Submit Code
       ↓
10. Challenge Paper
```

---

# Prizes

The total prize pool is **$5,000**.

| Place |      Prize |
| ----- | ---------: |
| 1st   | **$2,000** |
| 2nd   | **$1,200** |
| 3rd   |   **$800** |
| 4th   |   **$600** |
| 5th   |   **$400** |

The prize pool is distributed among the top five ranked teams. ([MavCeleb][1])

---

# Organizers

The organizing team includes researchers from:

* Johannes Kepler University Linz, Austria
* University of Michigan, USA
* University of Engineering and Technology Taxila, Pakistan
* Fortemedia Singapore
* Mohamed bin Zayed University of Artificial Intelligence, UAE

Named organizers include:

* Marta Moscati
* Swapnil Khandoker
* Muhammad Saad Saeed
* Shah Nawaz
* Fatima Noor
* Rohan Kumar Das
* Mubashir Noman
* Junaid Mir
* Muhammad Haroon Yousaf
* Khalid Malik
* Markus Schedl

([MavCeleb][1])

---

## Quick Technical Summary

```text
Challenge:
FLAG 2027 — Face-voice Association across LAnguages and Gender

Task:
Face + Voice → Same Person / Different Person

Dataset:
MAV-Celeb v4

Languages:
English + Bengali

Speakers:
100

Videos:
557

Speech:
71.5 hours

Train:
English

Unheard test:
Bengali

Tracks:
1. Language Impact
2. Gender Impact

Evaluation:
4 EER values

Metric:
Equal Error Rate (EER)
Lower = Better

Overall:
(EER1 + EER2 + EER3 + EER4) / 4

Baseline:
Fusion and Orthogonal Projection (FOP)

Progress submissions:
150 total / 15 per day

Evaluation submissions:
15 total

Prize pool:
$5,000

Registration deadline:
15 October 2026

Results:
23 November 2026

System description:
2 pages

Challenge paper:
10 December 2026
```

([MavCeleb][1])

[1]: https://mavceleb.github.io/dataset/competition.html "mavceleb.github.io"
