# V20 Mutual Reciprocity: Official CodaBench Results

**Challenge:** IEEE ICASSP 2027 Grand Challenge — FLAG 2027  
**Submission Package:** `archive/v13_v20/nayeem_v20_mutual_reciprocity/submission_v20_mutual_reciprocity.zip`  
**Evaluation Platform:** CodaBench (Competition ID: 18062)  
**Status:** Official All-Time SOTA  

---

## 1. Overall Performance

- **Average EER: 27.79%**  
  *(Mean over the 4 protocol cells of the English-trained model. Lower is better.)*

---

## 2. Per-Cell Breakdown

| Track | Test Language | Condition | Trials | Targets | EER |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`no_gender`** | English | heard | 1,008 | 504 | **18.45%** |
| **`no_gender`** | Bangla | unheard | 1,406 | 703 | **26.03%** |
| **`gender`** | English | heard | 982 | 491 | **28.92%** |
| **`gender`** | Bangla | unheard | 1,468 | 734 | **37.74%** |

---

## 3. Language Transfer (Heard vs Unheard)

| Track | Heard (English) | Unheard (Bangla) | Gap |
| :--- | :---: | :---: | :---: |
| **`no_gender`** | 18.45% | 26.03% | **+7.58%** |
| **`gender`** | 28.92% | 37.74% | **+8.82%** |

---

## 4. Key Highlights & Significance
1. **Sub-19% English Milestone**: `no_gender / English` achieved **18.45%**, our lowest error rate ever recorded on CodaBench (surpassing V16's 19.64%).
2. **First Sub-29% on Same-Gender English**: `gender / English` dropped to **28.92%** (previously ~30.14%).
3. **Bangla Generalization**: `gender / Bangla` dropped to **37.74%** (previously ~38.96%).
4. **Baseline for `nym` Suite**: This 27.79% average EER serves as the benchmark target that the new 8-model specialist ensemble (`nym_v0` through `nym_v4`) will aim to outperform.
