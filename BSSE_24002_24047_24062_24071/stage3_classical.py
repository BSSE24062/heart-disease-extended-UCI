import numpy as np
from metrics_utils import classification_metrics

LAMS = [0.001, 0.01, 0.1, 1.0]  # list of L2 regularization values we will test


def sigmoid(z):  # This function will convert the linear score into a probability between 0 and 1
    return 1 / (1 + np.exp(-z))


def train_logreg(X, y, lam=0.1, lr=0.5, epochs=500):  # This function will train logistic regression using batch gradient descent
    m, n = X.shape  # getting number of rows and features
    n_pos = y.sum()
    sw = np.where(y == 1, m / (2 * n_pos), m / (2 * (m - n_pos)))  # calculating inverse class frequency weights
    w = np.zeros(n)  # initializing weights to zero
    b = 0.0

    for _ in range(epochs):  # looping through epochs to update weights and bias
        err = sw * (sigmoid(X @ w + b) - y)  # calculating weighted prediction error
        w = w - lr * (X.T @ err / m + lam / m * w)  # updating weights with L2 penalty (bias is not penalized)
        b = b - lr * err.mean()  # updating bias

    return w, b


def predict_logreg(w, b, X):  # This function will return predicted probabilities for given data
    return sigmoid(X @ w + b)


def val_score(y, p):  # This function will calculate the validation score giving more priority to recall
    mt = classification_metrics(y, p)
    return 0.7 * mt["recall"] + 0.3 * mt["f1"]


def tune_lam(Xtr, ytr, Xva, yva):  # This function will find the best lambda value using the validation set only
    scores = []  # storing validation scores for each lambda
    for lam in LAMS:
        w, b = train_logreg(Xtr, ytr, lam)  # training model with current lambda
        pred_val = predict_logreg(w, b, Xva)
        scores.append(val_score(yva, pred_val))  # saving the score

    best_idx = int(np.argmax(scores))  # finding index of the highest score
    return LAMS[best_idx], max(scores)


def run_stage3(d, mask, names):  # This function will run stage 3 and compare full features vs GA selected features
    Xtr = d["Xtr"]  # getting train, val and test splits from dictionary
    Xva = d["Xva"]
    Xte = d["Xte"]
    ytr = d["ytr"]
    yva = d["yva"]
    yte = d["yte"]

    out = {}  # storing results for both models
    sel = mask.astype(bool)
    full_cols = np.ones(len(sel), bool)

    for tag, cols in (("LogReg Full", full_cols), ("LogReg GA", sel)):  # looping for both full and GA feature sets
        lam, _ = tune_lam(Xtr[:, cols], ytr, Xva[:, cols], yva)  # finding best lambda on validation data
        w, b = train_logreg(Xtr[:, cols], ytr, lam)  # training final model with best lambda
        pv = predict_logreg(w, b, Xva[:, cols])  # getting validation probabilities
        pt = predict_logreg(w, b, Xte[:, cols])  # getting test probabilities

        out[tag] = {
            "val_prob": pv,
            "test_prob": pt,
            "lam": lam,
            "n_feat": int(cols.sum()),
            "metrics": classification_metrics(yte, pt)
        }

        rounded_metrics = {k: round(v, 3) for k, v in out[tag]["metrics"].items()}
        print(f"{tag}: {cols.sum()} features, best lam={lam}, test={rounded_metrics}")

        if tag == "LogReg GA":  # if it is the GA model then we will display top positive and negative weights
            sel_names = [n for n, s in zip(names, sel) if s]
            order = np.argsort(w)  # sorting weight indices from smallest to largest
            pos = [(sel_names[i], round(float(w[i]), 2)) for i in order[::-1] if w[i] > 0][:4]  # getting top 4 positive weights
            neg = [(sel_names[i], round(float(w[i]), 2)) for i in order if w[i] < 0][:4]  # getting top 4 negative weights
            print("  Top positive weights:", pos)
            print("  Top negative weights:", neg)

    return out