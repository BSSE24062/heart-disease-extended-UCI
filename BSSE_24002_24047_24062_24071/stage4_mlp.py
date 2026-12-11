# Stage 4 - PyTorch MLP (SGD vs Adam) and False Negative Error Analysis.
# Owner: Zakki Ullah Baig (BSSE-24062)
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from metrics_utils import set_seed, classification_metrics, confusion_counts, roc_curve_np
from stage3_classical import val_score

BATCH, EPOCHS, PATIENCE = 32, 100, 12  # mini-batch size, max epochs, early stopping patience


# Simple 2-hidden-layer MLP for binary classification (Linear->ReLU->Dropout->Linear->ReLU->Sigmoid).
def build(d):
    return nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())


# Trains the MLP with SGD or Adam using inverse-frequency class weights and early stopping.
def train_mlp(opt_name, Xtr, ytr, Xva, yva):
    torch.manual_seed(42)
    model = build(Xtr.shape[1])
    opt = torch.optim.SGD(model.parameters(), lr=0.1) if opt_name == "SGD" \
        else torch.optim.Adam(model.parameters(), lr=0.001)
    bce = nn.BCELoss(reduction="none")
    n_pos = float(ytr.sum()); m = len(ytr)                  # positive count and total samples
    w1, w0 = m / (2 * n_pos), m / (2 * (m - n_pos))         # inverse-frequency class weights
    wloss = lambda p, y: (bce(p, y) * torch.where(y == 1, w1, w0)).mean()
    best, best_state, wait, tr_h, va_h = 1e9, None, 0, [], []  # checkpoint and loss tracking
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(m); tot = 0.0
        for i in range(0, m, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()                     # clear previous gradients
            loss = wloss(model(Xtr[b]), ytr[b]) # forward pass and weighted loss
            loss.backward()                     # backpropagation
            opt.step()                          # parameter update
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            v = wloss(model(Xva), yva).item()   # validation loss without gradient tracking
        tr_h.append(tot / m); va_h.append(v)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0  # save best weights
        else:
            wait += 1
            if wait >= PATIENCE:                # stop early if no improvement
                break
    model.load_state_dict(best_state); model.eval()         # restore best validation checkpoint
    return model, tr_h, va_h, int(np.argmin(va_h)) + 1


# Runs Stage 4: trains SGD & Adam MLPs, saves diagnostic plots, and analyzes false negatives.
def run_stage4(d, mask, prev, out_dir="."):
    set_seed(); torch.manual_seed(42)
    c = mask.astype(bool)                                   # GA-selected feature mask
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr, Xva, Xte = (T(d[k][:, c]) for k in ("Xtr", "Xva", "Xte"))
    ytr, yva = T(d["ytr"]).unsqueeze(1), T(d["yva"]).unsqueeze(1)
    res, curves = dict(prev), {}                            # includes Stage 3 models for comparison
    for name in ("SGD", "Adam"):
        model, trh, vah, be = train_mlp(name, Xtr, ytr, Xva, yva)
        with torch.no_grad():
            pv, pt = model(Xva).squeeze(1).numpy(), model(Xte).squeeze(1).numpy()
        res[f"MLP {name}"] = {"val_prob": pv, "test_prob": pt, "metrics": classification_metrics(d["yte"], pt)}
        curves[name] = (trh, vah, be)
        print(f"MLP {name}: stopped after {len(trh)} epochs, best epoch {be}")

    # plot training vs validation loss curves
    plt.figure(figsize=(6, 3.6))
    for name, ls in (("SGD", "-"), ("Adam", "--")):
        trh, vah, be = curves[name]
        plt.plot(trh, ls, label=f"{name} train"); plt.plot(vah, ls, label=f"{name} val", alpha=.7)
    plt.xlabel("Epoch"); plt.ylabel("Weighted BCE loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_mlp_loss.png", dpi=300); plt.close()

    # select best overall model on validation score only (test set stays untouched)
    best = max(res, key=lambda k: val_score(d["yva"], res[k]["val_prob"]))
    pred = (res[best]["test_prob"] >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_counts(d["yte"], pred)
    print(f"Best by validation score: {best} | confusion (tn,fp,fn,tp)=({tn},{fp},{fn},{tp})")
    plt.figure(figsize=(3.4, 3)); sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"]); plt.title(best, fontsize=9)
    plt.tight_layout(); plt.savefig(f"{out_dir}/fig3_confusion_matrix.png", dpi=300); plt.close()
    plt.figure(figsize=(4.2, 3.6))
    for k, v in res.items():
        fpr, tpr, auc = roc_curve_np(d["yte"], v["test_prob"]); plt.plot(fpr, tpr, label=f"{k} ({auc:.3f})")
    plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{out_dir}/fig4_roc_curves.png", dpi=300); plt.close()

    # error analysis on missed disease cases (raw values; NaN means imputed)
    raw = d["raw_te"].copy(); raw["pred"] = pred; raw["prob"] = res[best]["test_prob"].round(3)
    fns = raw[(raw["num"] > 0) & (raw["pred"] == 0)]        # false negatives
    tps = raw[(raw["num"] > 0) & (raw["pred"] == 1)]        # true positives
    show = ["age", "sex", "cp", "trestbps", "chol", "thalach", "oldpeak", "ca", "thal", "num", "prob"]
    print(f"\nFalse negatives ({len(fns)}) - NaN means the value was missing and imputed:\n{fns[show].to_string()}")
    print("\nMedians, false negatives vs true positives:")
    print(pd.DataFrame({"FN": fns[show[:7]].median(), "TP": tps[show[:7]].median()}).round(2).T.to_string())
    print("Missing rate FN vs TP:", {c: (round(float(fns[c].isna().mean()), 2), round(float(tps[c].isna().mean()), 2)) for c in ("ca", "thal", "chol")})
    print("Severity (num) of FNs:", fns["num"].value_counts().to_dict(), "| Severity of TPs:", tps["num"].value_counts().to_dict())
    return res, best