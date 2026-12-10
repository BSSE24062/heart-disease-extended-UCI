"""Stage 3 - From-scratch L2 Logistic Regression (Lectures 18-19). Owner: BSSE24002."""
import numpy as np
from metrics_utils import classification_metrics

LAMS = [0.001, 0.01, 0.1, 1.0]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train_logreg(X, y, lam=0.1, lr=0.5, epochs=500):
    """Batch gradient descent, balanced class weights, L2 penalty lam/(2m)*||w||^2."""
    m, n = X.shape
    n_pos = y.sum()
    sw = np.where(y == 1, m / (2 * n_pos), m / (2 * (m - n_pos)))   # inverse class frequency
    w, b = np.zeros(n), 0.0
    for _ in range(epochs):
        err = sw * (sigmoid(X @ w + b) - y)
        w = w - lr * (X.T @ err / m + lam / m * w)    # bias is not penalised
        b = b - lr * err.mean()
    return w, b


def predict_logreg(w, b, X):
    return sigmoid(X @ w + b)


def val_score(y, p):
    """Recall-first score used for model selection on the validation set."""
    mt = classification_metrics(y, p)
    return 0.7 * mt["recall"] + 0.3 * mt["f1"]


def tune_lam(Xtr, ytr, Xva, yva):
    """Pick lam on the validation set only."""
    scores = []
    for lam in LAMS:
        w, b = train_logreg(Xtr, ytr, lam)
        scores.append(val_score(yva, predict_logreg(w, b, Xva)))
    return LAMS[int(np.argmax(scores))], max(scores)


def run_stage3(d, mask, names):
    Xtr, Xva, Xte, ytr, yva, yte = (d[k] for k in ("Xtr", "Xva", "Xte", "ytr", "yva", "yte"))
    out, sel = {}, mask.astype(bool)
    for tag, cols in (("LogReg Full", np.ones(len(sel), bool)), ("LogReg GA", sel)):
        lam, _ = tune_lam(Xtr[:, cols], ytr, Xva[:, cols], yva)
        w, b = train_logreg(Xtr[:, cols], ytr, lam)
        pv, pt = predict_logreg(w, b, Xva[:, cols]), predict_logreg(w, b, Xte[:, cols])
        out[tag] = {"val_prob": pv, "test_prob": pt, "lam": lam, "n_feat": int(cols.sum()),
                    "metrics": classification_metrics(yte, pt)}
        print(f"{tag}: {cols.sum()} features, best lam={lam}, test={ {k: round(v, 3) for k, v in out[tag]['metrics'].items()} }")
        if tag == "LogReg GA":   # interpret weights (log-odds per standardised unit)
            sel_names = [n for n, s in zip(names, sel) if s]
            order = np.argsort(w)
            pos = [(sel_names[i], round(float(w[i]), 2)) for i in order[::-1] if w[i] > 0][:4]
            neg = [(sel_names[i], round(float(w[i]), 2)) for i in order if w[i] < 0][:4]
            print("  Top positive weights:", pos)
            print("  Top negative weights:", neg)
    return out
