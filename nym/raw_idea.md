Me:
I have some faces & their voices pair. many laungae.
Train set: 5 language
Test set another new 2 language & 3 from train.
test set has unseen & unheard section. 

IF I AM TO reduce error (eer) of my ML system that does face voice asscociation?

what metholodogy should I check out as a vetern ML Engineer. I need absuolte less eer.
---------------------
AI:
Yes. For this problem, I would **not** start by simply making the face encoder and voice encoder bigger. Your setup is essentially **cross-modal speaker verification / face–voice association under domain and language shift**, with a particularly difficult **unseen-language + unseen-speaker** test regime.

If the objective is **minimum possible EER**, I would investigate these directions in roughly this order:

### 1. Build the right evaluation first

Your test has:

* **3 seen languages** → train/test language overlap
* **2 unseen languages** → language/domain generalization
* unseen/heard? section → likely **unseen speakers and/or unheard utterances**

You should report EER separately:

| Condition                         | What it tells you                             |
| --------------------------------- | --------------------------------------------- |
| Seen language + seen speakers     | In-domain capability                          |
| Seen language + unseen speakers   | Speaker generalization                        |
| Unseen language + unseen speakers | **Cross-lingual generalization**              |
| Unheard utterance                 | Generalization to new recording               |
| All combined                      | Actual competition/generalization performance |

Don't optimize only the aggregate EER. You can easily improve the seen-language subset while making the unseen-language EER worse.

---

# 2. Think of it as metric learning, not classification

The core objective should be:

> Given face \(f\) and voice \(v\), make embeddings of the **same identity close** and different identities far apart.

Something like:

$$
z_f = F_{\theta}(face)
$$

$$
z_v = V_{\phi}(voice)
$$

and

$$
sim(f,v)=\frac{z_f^Tz_v}{||z_f||||z_v||}
$$

Then optimize the cross-modal similarity.

I would investigate:

### Contrastive learning

$$
L = -\log
\frac{\exp(sim(f_i,v_i)/\tau)}
{\sum_j \exp(sim(f_i,v_j)/\tau)}
$$

But **hard-negative contrastive learning** is much more interesting for your problem.

---

# 3. Hard negative mining is probably one of your biggest levers

Suppose:

```text
Face A
Voice A     ← positive

Face A
Voice B     ← negative
```

Random negatives become too easy very quickly.

Instead find:

```text
Face A
Voice B    similarity = 0.82
Face A
Voice C    similarity = 0.79
Face A
Voice D    similarity = 0.77
```

and aggressively train against these.

This directly attacks the examples responsible for your EER.

I'd experiment with:

**Batch-hard / semi-hard negative mining**

and eventually:

**Cross-modal hard-negative mining from the entire training embedding bank.**

This can be much more important than another 1–2B parameters in the encoder.

---

# 4. Use a very strong pretrained face model

Don't train face identity representation from scratch.

You want something whose embedding is already extremely identity-discriminative.

For example:

```text
Face image/video
       ↓
Strong face detector/alignment
       ↓
Face recognition backbone
       ↓
Identity embedding
```

The face side should ideally be relatively **language-independent**.

The interesting problem is then:

> Can the voice representation encode identity information in a way that aligns with the visual identity space?

---

# 5. The voice side is probably your biggest problem

Because your test contains **two languages never seen during training**, don't let your voice encoder become a language classifier.

A naïve model can learn:

```text
voice → language characteristics → speaker
```

instead of:

```text
voice → speaker characteristics
```

You want to explicitly encourage:

$$
z_{voice} \approx identity
$$

while suppressing:

$$
z_{voice} \approx language
$$

### Very interesting experiment: adversarial language invariance

Have:

```text
                 → speaker embedding
Audio → encoder
                 → language classifier
```

Then use gradient reversal:

```text
Audio
  ↓
Voice Encoder
  ↓
Speaker Embedding ─────────→ Face/Voice matching
       │
       ↓ GRL
Language Classifier
```

The encoder is trained to make speaker identity predictable while making language difficult to predict.

That is **very relevant to your unseen-language setting**.

---

# 6. Separate speaker information from linguistic information

I'd seriously investigate disentanglement.

Conceptually:

$$
z_v = [z_{speaker}, z_{language}]
$$

You want your matching system to primarily use:

$$
z_{speaker}
$$

rather than:

$$
z_{language}
$$

Possible architecture:

```text
                 ┌── Speaker embedding
Audio → Encoder ─┤
                 └── Language embedding
```

Then:

```text
Face embedding
      ↓
Speaker space
      ↑
Voice speaker embedding
```

while language information is either discarded or explicitly separated.

This is particularly valuable because your **unseen languages create a distribution shift**.

---

# 7. Don't use only one utterance → one embedding

If you have longer audio, try:

```text
Audio
 ↓
multiple segments
 ↓
voice embeddings
 ↓
aggregation
 ↓
speaker embedding
```

For example:

```text
10 sec audio

 ├── 0–2 sec
 ├── 2–4 sec
 ├── 4–6 sec
 ├── 6–8 sec
 └── 8–10 sec
       ↓
   embeddings
       ↓
 attention / statistics pooling
       ↓
 final embedding
```

This can reduce the influence of:

* phoneme content
* transient noise
* silence
* emotional expression
* individual bad segments

---

# 8. Use augmentation aggressively

For voice:

* noise
* reverberation
* codec distortion
* speed perturbation
* pitch perturbation
* volume
* room impulse responses
* background speech
* music/noise
* microphone simulation

For face:

* illumination
* crop
* blur
* compression
* scale
* pose
* occlusion
* color variation

But be careful:

**Don't use augmentation that destroys identity cues.**

---

# 9. Cross-modal fusion should happen late

I'd start with:

```text
Face → Face Encoder → 512/768D
                         ↓
                       cosine
                         ↑
Voice → Voice Encoder → 512/768D
```

rather than throwing raw face + audio into a giant multimodal transformer.

Why?

Because your task isn't:

> "Understand this person."

It's:

> **"Are these two observations the same person?"**

A clean metric-learning formulation makes optimization and debugging much easier.

---

# 10. Then experiment with learned scoring

Instead of only:

$$
score = cosine(z_f,z_v)
$$

try:

$$
score = MLP([z_f,z_v,|z_f-z_v|,z_f\odot z_v])
$$

For example:

```text
face embedding ───────┐
                      │
voice embedding ──────┤
                      ├→ Matching MLP → score
|face - voice| ───────┤
face × voice ─────────┘
```

Train this specifically for verification.

However, **keep cosine/PLDA-style scoring as a baseline**, because learned scorers can overfit your training distribution.

---

# 11. Calibration can reduce your actual EER

This is often overlooked.

EER depends on the score distributions:

```text
         SAME
       █████████
     █████████████
                 \
                  \

                         DIFFERENT
                         █████████
                       █████████████
```

You want to maximize separation between:

$$
P(s|same)
$$

and

$$
P(s|different)
$$

Experiment with:

* cosine
* normalized cosine
* temperature scaling
* logistic regression calibration
* PLDA
* cohort normalization
* score normalization

For speaker verification, **score normalization** can be surprisingly useful.

---

# 12. VERY IMPORTANT: language-balanced training

Suppose your training set is:

```text
English      50%
Spanish      25%
French       15%
German        8%
Italian       2%
```

Your model can implicitly exploit the language distribution.

Instead use balanced sampling:

```text
Language A ─┐
Language B ─┤
Language C ─┤
Language D ─┤ → balanced batches
Language E ─┘
```

And importantly:

### Don't allow positive pairs to be trivially language-matched.

If every positive pair has:

```text
Face person X
Voice person X speaking language A
```

and most negatives are other languages, the model can exploit language statistics.

Construct negatives so that:

```text
Face X + Voice Y
```

has **the same language distribution as positives**.

This is a very important experimental control.

---

# 13. Cross-language positive training if your data allows it

If the same person has:

```text
Person A
 ├── English voice
 ├── Bengali voice
 ├── Spanish voice
 └── French voice
```

this is **extremely valuable**.

Train:

```text
Face A ↔ English A
Face A ↔ Bengali A
Face A ↔ Spanish A
Face A ↔ French A
```

and potentially:

```text
English A ↔ Bengali A
Spanish A ↔ French A
```

as speaker-level positives.

You're essentially forcing the model to learn:

> "These voices are the same person despite speaking different languages."

That is exactly the invariance you want for your test.

---

# 14. If you have multiple modalities, exploit them

If your face data is actually video rather than a single image:

```text
Video
 ↓
Face tracking
 ↓
multiple face frames
 ↓
Face embeddings
 ↓
temporal aggregation
```

Similarly:

```text
Audio
 ↓
segments
 ↓
voice embeddings
 ↓
temporal aggregation
```

Then match:

$$
sim(
Agg(F_1,F_2,...F_n),
Agg(V_1,V_2,...V_m)
)
$$

rather than relying on one frame + one audio window.

---

# 15. Consider pretrained speaker embeddings

This is something I'd benchmark before designing a complicated architecture.

Use a strong pretrained speaker-recognition model as your voice backbone.

Then compare:

```text
A. pretrained voice encoder + frozen
B. pretrained voice encoder + fine-tuning
C. pretrained voice encoder + LoRA
D. pretrained voice encoder + metric-learning fine-tuning
```

The best result may come from **fine-tuning a very strong speaker model**, rather than training your own audio encoder.

---

# 16. And don't blindly fine-tune everything

I'd run an ablation:

| Voice     | Face      | Training    |
| --------- | --------- | ----------- |
| frozen    | frozen    | scorer only |
| frozen    | trainable | metric      |
| trainable | frozen    | metric      |
| trainable | trainable | metric      |
| LoRA      | LoRA      | metric      |

You may discover that one modality is already excellent and only the other needs adaptation.

---

# 17. The most important experiment: leave-language-out validation

Since your final test contains unseen languages, your validation must simulate it.

Don't do:

```text
Train: A B C D E
Validation: A B C D E
```

Do:

```text
Fold 1
Train: B C D E
Validation: A

Fold 2
Train: A C D E
Validation: B

...
```

Even better:

```text
Train languages:
A B C

Validation:
D

Test:
E F
```

This tells you which architecture actually generalizes to an unseen language.

Otherwise you'll optimize for the wrong problem.

---

# 18. Optimize specifically around EER

Don't just monitor:

```text
loss ↓
accuracy ↑
AUC ↑
```

Track:

```text
EER
TAR @ FAR=1%
TAR @ FAR=0.1%
minDCF
ROC
DET curve
```

For an association system, **ROC-AUC can look excellent while EER is still bad**.

Your actual target should be something like:

```text
EER
├── overall
├── language-wise
├── seen-language
├── unseen-language
├── speaker-wise
└── recording-wise
```

---

# 19. Hard-negative mining + language-balanced sampling

If I had your dataset and the mandate was:

> **"I don't care about elegance. Get the EER as low as possible."**

I'd make this one of the first serious pipelines:

```text
                 TRAINING

Face ──→ Face Encoder ────────┐
                              │
                              ↓
                        Projection
                              │
                              ↓
                         Face Embedding
                              │
                              │ contrastive
                              │ / ArcFace
                              │ / InfoNCE
                              ↓
                         Matching Space
                              ↑
                              │
                         Voice Embedding
                              ↑
                              │
Audio → Voice Encoder → Projection
              │
              ↓
       language adversary
```

with:

**1. Language-balanced batches**

**2. Identity-balanced batches**

**3. Hard negative mining**

**4. Cross-language positive pairs**

**5. Strong augmentation**

**6. Language-adversarial training**

**7. Leave-one-language-out validation**

**8. Score calibration**

---

# 20. One thing I would investigate even more deeply

Your problem has an interesting possibility:

### Train the system around identity prototypes.

For each identity:

$$
P_i = \text{aggregate}(voice_{i,1},voice_{i,2},...,voice_{i,n})
$$

Then:

```text
             Person A
          ┌─────────────┐
Face A →  │ Identity A  │ ← voices A
          └─────────────┘

             Person B
Face B →  │ Identity B  │ ← voices B
```

Instead of asking:

> "Does this face match this particular utterance?"

ask:

> "Which identity representation does this voice belong to?"

This becomes a **prototype / metric-learning problem**.

For multiple recordings per person, this can be substantially more robust.

---

## If I were doing the research myself

I'd run this progression:

```text
Baseline
   ↓
Strong pretrained Face + Speaker encoders
   ↓
Cosine similarity
   ↓
Metric learning
   ↓
Language-balanced sampling
   ↓
Hard-negative mining
   ↓
Cross-language positive pairs
   ↓
Multi-segment aggregation
   ↓
Language-adversarial representation
   ↓
Learned scoring / calibration
   ↓
Ensemble / score fusion
```

And **every experiment gets evaluated on the same held-out unseen-language protocol**.

The biggest conceptual mistake I'd avoid is optimizing for **"speaker recognition accuracy"** instead of optimizing the **face↔voice score separation under unseen-language distribution shift**.

If you tell me **exactly what your data looks like** (number of identities, recordings/person, languages, face = image/video, audio duration, whether the same person appears in multiple languages, and your current face/voice models), I can design a **competition-grade architecture + loss + sampling strategy + validation protocol specifically aimed at minimizing EER**.

-----------------------------
Me:
Use a very strong pretrained face/voice model ? Tell me some names. and how we might use multiple face or multpile voice model too.
------------------------------
AI:
Yes. If your goal is **as-low-as-possible face↔voice association EER**, I would use **multiple pretrained specialists and fuse them**, rather than betting everything on one encoder.

## 1. Face models I'd test

### A. InsightFace / ArcFace — essential baseline

[InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo?utm_source=chatgpt.com)

Good candidates:

* **ArcFace R100**
* **ArcFace R50**
* **buffalo_l**
* **antelopev2 / Glint-based models**

InsightFace's model zoo provides ArcFace models and reports very strong verification results; its larger R100-class models are substantially stronger than mobile models on difficult verification benchmarks. ([InsightFace][1])

For your task I'd start with:

```text
Face Model 1 = ArcFace / R100
Face Model 2 = AdaFace
```

### B. AdaFace

AdaFace is particularly interesting if your faces have **varying image quality**.

Instead of treating every face equally, it incorporates image-quality information into the recognition learning process.

I would absolutely benchmark it against ArcFace.

---

# 2. Voice models I'd test

This is where things become really interesting.

### A. WeSpeaker

[WeSpeaker](https://github.com/wenet-e2e/wespeaker?utm_source=chatgpt.com)

I'd strongly consider:

* **ECAPA-TDNN**
* **ResNet / Res2Net**
* **DFResNet**
* **SimAM-ResNet**
* **WavLM + speaker model**

WeSpeaker provides pretrained speaker models and supports things such as cosine scoring, AS-Norm and PLDA. ([GitHub][2])

Their published VoxCeleb experiments are especially interesting: their **SimAM ResNet100**, pretrained on VoxBlink2, achieves substantially lower EER than their smaller ECAPA systems on the reported VoxCeleb evaluation. ([GitHub][3])

### B. ECAPA-TDNN

A very strong classical speaker embedding choice.

For example:

```text
Wespeaker ECAPA-TDNN
```

or

```text
SpeechBrain ECAPA-TDNN
```

[SpeechBrain ECAPA speaker model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb?utm_source=chatgpt.com)

ECAPA is particularly attractive because it's relatively efficient while being very strong for speaker verification. ([GitHub][3])

### C. WavLM

This is the one I'd particularly experiment with for your **unseen-language** problem.

Instead of:

```text
Audio → ECAPA → speaker embedding
```

try:

```text
Audio
 ↓
WavLM
 ↓
speaker projection head
 ↓
speaker embedding
```

Or:

```text
WavLM → ECAPA → speaker embedding
```

WeSpeaker actually has a WavLM recipe where WavLM features are fed into an ECAPA speaker model, with further joint fine-tuning. ([GitHub][3])

---

# 3. But here's the interesting part: MULTIPLE models

Suppose you have:

```text
FACE

              ┌→ ArcFace R100 ──→ 512D
Face ─────────┤
              └→ AdaFace ───────→ 512D
```

and:

```text
VOICE

              ┌→ ECAPA ─────────→ 192/256D
Audio ────────┼→ ResNet/Res2Net ─→ 512D
              └→ WavLM+ECAPA ───→ 192/256D
```

Now you have **multiple independent views of identity**.

That's potentially much more powerful than simply making one model bigger.

---

# 4. Don't concatenate everything immediately

I would **not** initially do:

```text
ArcFace
   +
AdaFace
   +
ECAPA
   +
WavLM
   ↓
giant vector
   ↓
MLP
```

Instead, calculate **independent scores**.

For example:

```text
                 Face
                  │
        ┌─────────┴─────────┐
        ↓                   ↓
    ArcFace              AdaFace
        │                   │
        │                   │
        └──────┬────────────┘
               │
          face representations


                 Voice
                  │
        ┌─────────┼─────────┐
        ↓         ↓         ↓
     ECAPA     ResNet      WavLM
        │         │         │
        └────┬────┴────┬────┘
             │         │
             ↓         ↓
          embeddings
```

Then calculate cross-modal scores.

---

# 5. Even better: build a score matrix

Suppose:

```text
F1 = ArcFace
F2 = AdaFace

V1 = ECAPA
V2 = ResNet
V3 = WavLM
```

You can calculate:

$$
S_{ij}=cos(F_i,V_j)
$$

giving:

|         | ECAPA | ResNet | WavLM |
| ------- | ----: | -----: | ----: |
| ArcFace |   S11 |    S12 |   S13 |
| AdaFace |   S21 |    S22 |   S23 |

So every face model gets compared against every voice model.

Then:

$$
S = \sum_{ij}w_{ij}S_{ij}
$$

The weights \(w_{ij}\) can be learned using your training/validation set.

---

# 6. This is where I'd seriously attack your EER

Instead of:

```text
ArcFace ↔ ECAPA
       ↓
    cosine
       ↓
     EER
```

try:

```text
                 ┌── ArcFace ───────┐
                 │                  │
Face ────────────┼── AdaFace ───────┼────┐
                 │                  │    │
                 └── Face Model 3 ──┘    │
                                          ↓
                                    Score Fusion
                                          ↑
                 ┌── ECAPA ──────────────┤
                 │                       │
Voice ───────────┼── ResNet ─────────────┤
                 │                       │
                 └── WavLM ─────────────┘
```

The fusion model could initially be extremely simple:

$$
S =
w_1S_{ArcFace,ECAPA}
+w_2S_{ArcFace,WavLM}
+w_3S_{AdaFace,ECAPA}
+...
$$

Then optimize \(w\).

---

# 7. But there's an even stronger approach

I'd create a **verification head over all pairwise scores**:

```text
[ArcFace × ECAPA]
[ArcFace × ResNet]
[ArcFace × WavLM]
[AdaFace × ECAPA]
[AdaFace × ResNet]
[AdaFace × WavLM]
        ↓
  6-dimensional vector
        ↓
 Logistic Regression / MLP
        ↓
    Match score
```

Example:

```text
[0.72,
 0.81,
 0.68,
 0.77,
 0.84,
 0.73]
       ↓
   scorer
       ↓
    0.93
```

This is extremely easy to train.

And importantly, **don't assume equal weights**.

Maybe your validation discovers:

```text
ArcFace × WavLM       very useful
AdaFace × WavLM       very useful
ArcFace × ECAPA       useful
AdaFace × ECAPA       useful
ArcFace × ResNet      less useful
AdaFace × ResNet      less useful
```

The fusion learns that.

---

# 8. I would also ensemble within a modality

You have another possibility.

### Multiple faces

If you have multiple frames:

```text
Face video

frame 1 ─→ ArcFace ─→ e1
frame 2 ─→ ArcFace ─→ e2
frame 3 ─→ ArcFace ─→ e3
...
frame N ─→ ArcFace ─→ eN

              ↓
       quality-weighted
          aggregation

              ↓

        Face embedding
```

Do the same with AdaFace.

Don't simply average blindly.

You can weight by:

* face detector confidence
* face quality
* blur
* pose
* illumination
* occlusion

So:

$$
z_f=\sum_i w_i z_i
$$

with

$$
\sum_iw_i=1
$$

---

# 9. Multiple voice segments can be even more useful

Suppose you have 10 seconds:

```text
0-2 sec
2-4 sec
4-6 sec
6-8 sec
8-10 sec
```

Run several voice models:

```text
                 ┌→ ECAPA
segment 1 ───────┼→ ResNet
                 └→ WavLM

segment 2 ───────┼→ ECAPA
                 ├→ ResNet
                 └→ WavLM

...
```

Then aggregate.

You could even have:

```text
Voice segment scores
       ↓
quality-aware attention
       ↓
final voice representation
```

This protects you from one bad speech segment dominating the decision.

---

# 10. For YOUR unseen-language problem, I'd prioritize these

If I had to build your first serious ensemble, I'd use:

### Face

**Model F1**

```text
ArcFace R100 / InsightFace
```

**Model F2**

```text
AdaFace
```

### Voice

**Model V1**

```text
ECAPA-TDNN
```

**Model V2**

```text
ResNet/Res2Net speaker model
```

**Model V3**

```text
WavLM → ECAPA speaker head
```

WeSpeaker's published results give a particularly good reason to test its larger ResNet/SimAM models alongside ECAPA rather than assuming ECAPA is always the best choice. ([GitHub][3])

---

# 11. Then fine-tune the ensemble on YOUR data

This is important.

Don't just take:

```text
pretrained models
        ↓
cosine
        ↓
EER
```

and stop.

Use the pretrained embeddings as **excellent starting representations**.

Then train:

```text
                  pretrained
Face ───────────→ Face Encoder ─────┐
                                    │
                                    ↓
                              Projection
                                    │
                                    ↓
                               Face space
                                    ↑
                                    │
                              Projection
                                    ↑
                                    │
Voice ──────────→ Voice Encoder ────┘
                  pretrained
```

with:

* contrastive loss
* InfoNCE
* ArcFace-style identity loss
* triplet/hard-negative loss
* cross-modal matching loss

Potentially **multi-task loss**:

$$
L =
L_{crossmodal}
+\lambda_1L_{speaker}
+\lambda_2L_{language-invariance}
$$

---

# 12. My preferred architecture for your competition

I'd seriously try this:

```text
                         FACE
                          │
             ┌────────────┴────────────┐
             ↓                         ↓
        ArcFace R100                AdaFace
             ↓                         ↓
            512D                      512D
             │                         │
             └────────────┬────────────┘
                          ↓
                    Face Projection
                          │
                          ↓
                     Face Embedding
                          │
                          │
                    CROSS MODAL
                       MATCHING
                          │
                          │
                     Voice Embedding
                          ↑
                    Voice Projection
                          ↑
             ┌────────────┴────────────┐
             │                         │
          ECAPA                    WavLM+ECAPA
             │                         │
            192D                      192D
             │                         │
             └──────────┬──────────────┘
                        │
                       VOICE
```

Then:

```text
             Pairwise similarities

        Arc × ECAPA
        Arc × WavLM
        Ada × ECAPA
        Ada × WavLM
              ↓
        score fusion
              ↓
         final score
              ↓
             EER
```

And I'd add a **third voice model (large ResNet/SimAM)** if GPU budget allows.

---

## One critical warning

Don't choose models because they have the lowest **published EER**.

Those EERs are on their own datasets and protocols. Your actual problem is unusual because you're asking for **cross-modal face↔voice matching + unseen languages**.

A model with a worse VoxCeleb EER can actually produce a better **face↔voice association EER** after fusion.

So I'd make a small benchmark:

```text
             YOUR VALIDATION SET

Face:
  ArcFace
  AdaFace

Voice:
  ECAPA
  ResNet
  WavLM

             ↓

15 combinations
             ↓

EER on:
  seen languages
  unseen-language simulation
  unseen speakers
  unseen utterances
```

Then select based on **your exact EER**, not leaderboard numbers.

And there is a particularly interesting research direction here: **domain-specific face models generally beat generic foundation models for face recognition, but score-level fusion with a foundation model has been shown to improve low-FAR performance**. ([Open Access CVF][4])

If you're targeting an actual **ICASSP/FLAG-style challenge**, I can next design the **exact 5-model ensemble + training losses + hard-negative sampler + score-fusion architecture** I'd use on a 24 GB/48 GB GPU to chase the lowest EER.

[1]: https://www.insightface.ai/guides/choose-face-recognition-model-and-evaluate?utm_source=chatgpt.com "Choosing a Face Recognition Model: 1:1, 1:N Testing, and Threshold Selection | InsightFace Guides"
[2]: https://github.com/wenet-e2e/wespeaker/blob/master/ROADMAP.md?utm_source=chatgpt.com "wespeaker/ROADMAP.md at master · wenet-e2e/wespeaker · GitHub"
[3]: https://github.com/wenet-e2e/wespeaker/blob/master/examples/voxceleb/v2/README.md?utm_source=chatgpt.com "wespeaker/examples/voxceleb/v2/README.md at master · wenet-e2e/wespeaker · GitHub"
[4]: https://openaccess.thecvf.com/content/ICCV2025W/FoundGen-Bio/html/Sony_Foundation_versus_Domain-specific_Models_Performance_Comparison_Fusion_and_Explainability_in_ICCVW_2025_paper.html?utm_source=chatgpt.com "ICCV 2025 Open Access Repository"
