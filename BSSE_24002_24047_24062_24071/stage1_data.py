import os
import numpy as np
import pandas as pd
from metrics_utils import RANDOM_STATE, classification_metrics
from stage3_classical import tune_lam, train_logreg, predict_logreg, val_score

DATA_DIR = os.environ.get("HEART_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "Processed"))
FILES = ["processed.cleveland.data", "processed.hungarian.data",
         "processed.switzerland.data", "processed.va.data"]           # Four UCI hospital files
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
CONT = ["age", "trestbps", "chol", "thalach", "oldpeak"]              # Continuous columns (IQR clipped)
NUM = CONT + ["ca"]                                                   # Numeric columns (median-imputed & scaled)
CAT = ["sex", "fbs", "exang", "cp", "restecg", "slope", "thal"]       # Categorical columns (mode-imputed)
OHE = ["cp", "restecg", "slope", "thal"]                              # Columns for one-hot encoding

# Stratified 70/15/15 split management
def stratified_split(y, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in (0, 1):                                                  # Shuffle and slice each class separately
        idx = rng.permutation(np.where(y == c)[0])
        a = int(0.70 * len(idx))
        b = a + int(0.15 * len(idx))
        for part, sl in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            part.extend(sl)
    return [rng.permutation(np.array(p)) for p in parts]

# Feature scaling (fitted on Train only)
def scale(kind, frames, ref):
    if kind == "standard":
        a = ref[NUM].mean()
        b = ref[NUM].std(ddof=0) + 1e-8
        f = lambda x: (x - a) / b
    else:
        a = ref[NUM].min()
        b = ref[NUM].max() - a + 1e-8
        f = lambda x: (x - a) / b
    out = []
    for df in frames:
        df = df.copy()
        df[NUM] = f(df[NUM])
        out.append(df.to_numpy(float))
    return out

# Main Stage 1 pipeline
def run_stage1():
    # Data loading and sentinel cleanup
    df = pd.concat([pd.read_csv(os.path.join(DATA_DIR, f), header=None, names=COLS, na_values="?")
                    for f in FILES], ignore_index=True)
    print(f"Rows: {len(df)}\nMissing before sentinel cleanup:\n{df.isna().sum()[df.isna().sum() > 0].to_dict()}")
    print("Impossible zeros:", {c: int((df[c] == 0).sum()) for c in ("chol", "trestbps")})
    for c in ("chol", "trestbps"):
        df[c] = df[c].replace(0, np.nan)                              # Replace impossible zeros with NaN
    print(f"Missing after sentinel cleanup:\n{df.isna().sum()[df.isna().sum() > 0].to_dict()}")
    y = (df["num"] > 0).astype(int).to_numpy()                        # Binary target (1 = disease, 0 = healthy)
    print(f"Class balance: no disease={int((y == 0).sum())}, disease={int(y.sum())} ({y.mean():.1%})")

    # Split before computing any statistics (prevents leakage)
    itr, iva, ite = stratified_split(y)
    X = df.drop(columns="num")
    tr, va, te = X.iloc[itr].reset_index(drop=True), X.iloc[iva].reset_index(drop=True), X.iloc[ite].reset_index(drop=True)
    print(f"Split sizes: train={len(tr)}, val={len(va)}, test={len(te)}")
    raw_te = df.iloc[ite].reset_index(drop=True)                      # Keep raw test rows for error analysis

    # Train-only imputation, IQR clipping, and one-hot encoding
    fill = pd.concat([tr[NUM].median(), tr[CAT].mode().iloc[0]])
    tr, va, te = (s.fillna(fill) for s in (tr, va, te))
    q1, q3 = tr[CONT].quantile(.25), tr[CONT].quantile(.75)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    tr, va, te = (s.assign(**s[CONT].clip(lower=lo, upper=hi, axis=1)) for s in (tr, va, te))
    tr = pd.get_dummies(tr, columns=OHE, drop_first=True, dtype=float)
    cols = list(tr.columns)                                           # Train columns used to align Val/Test
    va, te = (pd.get_dummies(s, columns=OHE, dtype=float).reindex(columns=cols, fill_value=0.0) for s in (va, te))

    # Scaler comparison on validation set
    best = None
    for kind in ("standard", "minmax"):
        Xtr, Xva, Xte = scale(kind, (tr, va, te), tr)
        lam, sc = tune_lam(Xtr, y[itr], Xva, y[iva])
        w, b = train_logreg(Xtr, y[itr], lam)
        mt = classification_metrics(y[iva], predict_logreg(w, b, Xva))
        print(f"{kind:8s} val: recall={mt['recall']:.3f} f1={mt['f1']:.3f} auc={mt['roc_auc']:.3f} "
              f"score={sc:.3f} (lam={lam})")
        if best is None or sc > best[0]:
            best = (sc, kind, Xtr, Xva, Xte)
    print(f"Kept scaler: {best[1]} | {len(cols)} features after encoding")
    return {"Xtr": best[2], "Xva": best[3], "Xte": best[4], "ytr": y[itr], "yva": y[iva],
            "yte": y[ite], "names": cols, "raw_te": raw_te, "scaler": best[1]}