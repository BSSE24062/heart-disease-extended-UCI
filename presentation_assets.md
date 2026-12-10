# Group 5 – Presentation Assets (Heart Disease, UCI)

All numbers come from `run_output.txt` (single run, `RANDOM_STATE = 42`). Figures are in `group5_heart_disease/`.

---

## 1. Canva-Ready Infographic Blueprint

**Canvas:** A4 portrait or 16:9 landscape (16:9 is easier to narrate in a 2-minute video).
**Layout:** title strip on top, then four equal blocks (2×2 or one row of four), then a one-line takeaway strip at the bottom.
**Palette:** navy #1F3A5F, teal #2A9D8F, soft red #E76F51 (false negatives only), light grey background.

**Title strip:** *Predicting Heart Disease: Data Hygiene → GA Feature Selection → Logistic Regression → MLP*
Subtitle: *UCI Heart Disease, 920 patients, 509 disease (55.3%) | Group 5, ITU Lahore*

### Block 1 – Stage 1: Data Hygiene (Zakki Ullah Baig, BSSE24062)
- **Mini flow (icons left to right):** 4 UCI files → sentinel zeros to NaN → 70/15/15 stratified split → Train-only impute and IQR clip → one-hot (18 features) → scale
- **Big numbers:** `920` rows | `173` impossible zeros fixed (chol 172, trestbps 1) | `643 / 137 / 140` split
- **Missing after cleanup (small bar list):** ca 611, thal 486, slope 309, chol 202
- **Callout box:** Standard vs MinMax on validation: recall 0.829 / F1 0.840 vs **0.882 / 0.865**. MinMax kept.
- **Plot:** none (use icons and a two-bar mini chart for the scaler comparison)

### Block 2 – Stage 2: GA vs Hill Climbing (Hamdoon Zafar, BSSE24071)
- **Formula strip:** `F = 0.70·Recall + 0.30·F1 − 0.05·(Σx / L)`
- **Setup line:** 18-bit chromosome | pop 20 | 30 gens | tournament k=3 | pc 0.8 | pm 1/L | 2 elites | 600 evals each
- **Big numbers:** GA `0.8892` vs Hill Climbing `0.8704` | `18 → 5` features
- **Plot placement:** `fig1_ga_vs_hc.png` fills most of the block
- **Chips (selected features):** sex, chol, oldpeak, cp_2, restecg_1

### Block 3 – Stage 3: NumPy Logistic Regression (Abdur Rafay, BSSE24002)
- **Setup line:** sigmoid + cross-entropy, class weights, L2, lambda = 0.001 (chosen on validation)
- **Mini table (test set):**

| Model | Recall | F1 | AUC |
|---|---|---|---|
| Full (18) | 0.818 | 0.813 | 0.859 |
| GA (5) | 0.792 | 0.767 | 0.806 |

- **Weight bars (GA model, MinMax scale):** oldpeak +3.06, sex +1.29, chol +0.68, restecg_1 +0.43, cp_2 −2.00
- **Callout:** Five features give up 0.046 F1 and 0.053 AUC.

### Block 4 – Stage 4: MLP and Error Analysis (Rameen Zahra, BSSE24047)
- **Architecture strip:** Linear 32 → ReLU → Dropout 0.2 → Linear 16 → ReLU → Linear 1 → Sigmoid
- **Mini table (test set):**

| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| MLP SGD (lr 0.1) | 0.818 | 0.716 | 0.764 | 0.800 |
| MLP Adam (lr 0.001) | 0.623 | 0.787 | 0.696 | 0.795 |

- **Plot placement:** `fig3_confusion_matrix.png` (left, GA logistic regression: TN 42, FP 21, FN 16, TP 61) and `fig4_roc_curves.png` (right). Optional: `fig2_mlp_loss.png` as a small inset.
- **Red callout (false negatives):** 16 missed patients | 14 are mild (num = 1) | 15 of 16 had no `ca` value | median oldpeak 0.0 vs 1.2 for caught cases

**Bottom strip:** *Full logistic regression had the best test F1 (0.813). The GA gave a 5-feature model. Missing ca and thal cause most false negatives.*

---

## 2. Two-Minute Video Script (about 277 words, four 30-second blocks, no speed-up)

Read at a normal pace. Show the matching infographic block while each part is spoken.

### Stage 1 – Data Hygiene (0:00–0:30)
We worked on the UCI Heart Disease data: 920 patients from four hospitals, 509 with disease. Stage one is data hygiene. Zeros in cholesterol and blood pressure are impossible, so 173 of them became missing values. We split the data 70, 15, 15 before computing any statistic, so nothing leaks. Medians, modes and clipping limits come from the training set only. MinMax scaling beat Standard on validation, recall 0.882 against 0.829.

### Stage 2 – GA vs Hill Climbing (0:30–1:00)
Stage two is feature selection. Each chromosome has 18 bits, one per feature. Fitness rewards recall and F1 on validation and charges a small penalty for every feature kept. The genetic algorithm ran 30 generations with tournament selection, crossover and mutation. Hill climbing with random restarts got the same 600 evaluations. The GA reached fitness 0.889 against 0.870 and kept only five features. The curve shows it ahead from the first generations.

### Stage 3 – Logistic Regression (1:00–1:30)
Stage three is logistic regression written from scratch in NumPy, with class weights and an L2 penalty. On the test set, the full model scored recall 0.818 and F1 0.813. The GA subset with five features scored recall 0.792 and F1 0.767. So five features gave up a little performance, and the full model stayed better. The strongest weight in the subset is oldpeak, the ST depression measurement.

### Stage 4 – MLP and Error Analysis (1:30–2:00)
Stage four is a PyTorch MLP, comparing SGD and Adam. SGD matched recall 0.818, but precision was 0.716. Adam only reached recall 0.623. The model with the best validation score, the GA logistic regression, missed 16 patients. Fifteen of them had no ca value, so imputation made them look healthy. Our next step is handling missing ca and thal values better, for example with indicator columns.

*Timing tip: about 2.3 words per second. If a block runs long, cut the last sentence of that block, never speed up the recording.*
