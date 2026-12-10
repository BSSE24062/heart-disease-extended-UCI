# Group 5 – Viva Defense Guide (Heart Disease, UCI)

## Pipeline summary (every member must know this)

We merged the four UCI heart disease files (920 patients, 509 with disease) and made the label binary (`num > 0`). Stage 1 (Zakki) turns impossible zeros into NaN, splits 70/15/15 with stratification **before** computing any statistic, then imputes, clips outliers, one-hot encodes and scales using Train statistics only; MinMax beat Standard on validation. Stage 2 (Hamdoon) runs a genetic algorithm over an 18-bit feature mask with a recall-first fitness on the validation set and compares it with random-restart hill climbing under the same 600 evaluations; the GA kept 5 features. Stage 3 (Abdur) trains a NumPy L2-regularized, class-weighted logistic regression on all 18 features and on the GA subset. Stage 4 (Rameen) trains a PyTorch MLP on the GA features with SGD and Adam, plots the diagnostics, and studies the false negatives. No scikit-learn is used anywhere.

**Numbers to remember:** 173 zeros fixed (172 chol, 1 trestbps) | split 643/137/140 | GA 0.8892 vs HC 0.8704 | 18 → 5 features (sex, chol, oldpeak, cp_2, restecg_1) | test recall: LogReg Full 0.818, LogReg GA 0.792, MLP SGD 0.818, MLP Adam 0.623 | best-by-validation model (LogReg GA): TN 42, FP 21, FN 16, TP 61.

---

## Stage 1 – Data Hygiene (Zakki Ullah Baig, BSSE24062)

**Q1. What is data leakage and where could it happen in this stage?**
Leakage is when information from validation or test data influences training, so the reported score is too optimistic. It would happen if we computed medians, IQR limits, scaler statistics or the one-hot columns on the full dataset. We split first and fit every statistic on Train only, then reused those numbers on Val and Test.

**Q2. Why did you replace 0 with NaN in `chol` and `trestbps`?**
A cholesterol of 0 or a resting blood pressure of 0 is impossible, so it is a sentinel for "not measured", not a real reading. Left in, it would pull the mean and standard deviation and teach the model a false pattern. After the fix, chol had 202 missing values and trestbps 60.

**Q3. Compare Standard and MinMax scaling. Why did MinMax win?**
Standard is `(X − mu) / (sd + 1e-8)` and MinMax is `(X − min) / (max − min + 1e-8)`, both with Train statistics. On validation, MinMax gave recall 0.882 and F1 0.865 versus 0.829 and 0.840 for Standard. We had already clipped outliers, which removes MinMax's main weakness, but it is one split and a small validation set, so the gap is not proof.

**Q4. Why median for numeric and mode for categorical columns, and what is the risk here?**
The median is not pulled by skew and the mode keeps a valid category. The risk is that `ca` is 66% missing and `thal` 53% missing. The Train median of `ca` is 0 and the mode of `thal` is 3 (normal), so unknown patients look healthy. That is exactly what we see in the false negatives.

**Q5. How did you encode categorical features without misaligning Val and Test?**
`pd.get_dummies(..., drop_first=True)` on Train defines the column list. Val and Test are encoded without `drop_first` and then `.reindex(columns=train_cols, fill_value=0.0)`, so they get the same columns in the same order and unseen categories cannot add new ones. This also avoids dropping a different category in a split that happens to lack one. We ended with 18 features.

---

## Stage 2 – GA vs Hill Climbing (Hamdoon Zafar, BSSE24071)

**Q1. How is a feature subset encoded as a chromosome?**
It is a binary chromosome of length L = 18; bit i = 1 means feature i is used. Binary suits yes/no selection (Lecture 13). If a chromosome is all zeros we flip one random bit, because a model needs at least one feature.

**Q2. Explain the fitness function and why it uses validation data.**
`F = 0.70·Recall + 0.30·F1 − 0.05·(Σx/L)`. Recall gets the most weight because a false negative is the costly error, F1 stops the GA from predicting everyone as sick, and the last term gives a small reward for fewer features. It uses the validation set so the test set stays untouched.

**Q3. How does tournament selection work and what does k control?**
We pick k = 3 random individuals and the fittest becomes a parent. A larger k gives stronger selection pressure and risks premature convergence, a smaller k keeps diversity. Unlike roulette, it works with any fitness range and only needs the ranking.

**Q4. What do crossover, mutation and elitism do here?**
Single-point crossover (pc = 0.8) swaps tails of two parent masks, mixing good feature groups. Bit-flip mutation with pm = 1/L flips about one bit per chromosome and keeps variety. Elitism copies the top 2 unchanged so the best fitness never goes down.

**Q5. How did the GA compare with hill climbing, and what are the limits?**
Both got 600 fitness evaluations. The GA reached 0.8892 and hill climbing (random restarts, steepest ascent, 8 features) 0.8704, because a single climber stops at a local optimum while the population explores several regions. It is one seed, and the GA may have fitted the 137 validation patients: its 5-feature model scored lower on test than the full model.

---

## Stage 3 – Logistic Regression in NumPy (Abdur Rafay, BSSE24002)

**Q1. Why the sigmoid, and what does a weight mean?**
The sigmoid squashes the linear score `θᵀx` into a probability between 0 and 1. The linear part is the log-odds, so one unit increase in a feature adds its weight to the log-odds, or multiplies the odds by `e^weight`. In our GA model `oldpeak` has the largest positive weight (3.06) on a MinMax-scaled feature.

**Q2. Why cross-entropy instead of squared error, and what is the gradient?**
Squared error through a sigmoid is non-convex in the weights, while cross-entropy keeps the problem convex and punishes confident mistakes heavily. The gradient is `Xᵀ(h − y)/m`, the same form as linear regression (Lecture 19). Our code adds the class weights and the L2 term to this.

**Q3. What does L2 regularization do and how did you pick λ?**
It adds `λ/(2m)‖w‖²` to the loss, which shrinks weights and reduces overfitting; the bias is not penalized. We tried λ in {0.001, 0.01, 0.1, 1.0} and chose by validation score (0.7·Recall + 0.3·F1). λ = 0.001 won for both feature sets, so regularization was weak on this data.

**Q4. Why class weights?**
Each class gets weight `m / (2·n_class)`, so the rarer class counts more in the loss. Here the classes are close (55.3% disease), so the effect is small, but the same code protects recall if the balance shifts. It pushes the model toward catching disease, matching our clinical goal.

**Q5. How did the full model compare with the GA subset, and how do you explain it?**
Full (18 features): recall 0.818, F1 0.813, AUC 0.859. GA (5 features): recall 0.792, F1 0.767, AUC 0.806. The GA dropped useful features such as `thalach`, `exang` and `ca`; the likely cause is that fitness came from a small validation set, but we did not test that explanation.

---

## Stage 4 – MLP and Error Analysis (Rameen Zahra, BSSE24047)

**Q1. Why ReLU in the hidden layers and sigmoid only at the output?**
Sigmoid derivatives are at most 0.25, so multiplying many of them through layers shrinks gradients (vanishing gradients). ReLU has gradient 1 for positive inputs, so it trains faster in hidden layers. The output needs a probability for binary classification, so it uses a sigmoid with `BCELoss`.

**Q2. What does Dropout do and why call `model.eval()`?**
During training, Dropout(0.2) randomly switches off 20% of hidden units and rescales the rest by `1/(1−p)`, so no unit can be relied on alone. In `model.eval()` all units are active and the output is deterministic. Forgetting `eval()` would give noisy validation and test predictions.

**Q3. How does early stopping work in your loop?**
We track the weighted validation loss each epoch, save the best weights with `copy.deepcopy(model.state_dict())`, and stop after 12 epochs without improvement. Then we load the best checkpoint, not the last weights. SGD stopped at epoch 37 (best 25) and Adam at epoch 66 (best 54).

**Q4. SGD vs Adam: what differs and what did you see?**
SGD uses one global learning rate (0.1). Adam keeps running averages of the gradient and squared gradient to give each weight its own step (lr 0.001). On test, SGD had recall 0.818 and F1 0.764, Adam recall 0.623 and F1 0.696 at threshold 0.5. We did not tune the threshold or learning rate, so this is a comparison of these settings, not a general claim about the optimizers.

**Q5. Why do false negatives matter, and what did your error analysis find?**
A false negative sends a sick patient home, so it is the worst error clinically. The GA logistic regression (best validation score) made 16 on the test set; 14 were mild (num = 1), and 15 of 16 had no `ca` value, which we imputed as 0. Their median `oldpeak` was 0.0 versus 1.2 for correctly caught patients. Lowering the threshold would raise recall at the cost of precision, which is the trade-off the ROC curve shows.
