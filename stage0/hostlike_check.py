"""Host-likeness check for a batch of newly generated passages (the "判定器" for plan B, stage 1 onward).

    python stage0/hostlike_check.py NEW.csv train.csv
NEW.csv needs columns model, text. For every model with >= 40 new passages it prints:
  AUC   host-vs-new on topic-free style features (0.5 = indistinguishable from the host; best public sources: 0.54-0.75)
  the features that differ most (new - host, as rates per 100 words), and the share of passages with characters the
  host almost never uses (* ! / ( … – digits).
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import style

new, tr = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
FH, FN = style.features(tr.text), style.features(new.text)
RARE = r"[*!/(…–]|\.\.\.|\d"
for m in sorted(set(new.model) & set(tr.model)):
    h, g = FH[tr.model.values == m], FN[new.model.values == m]
    if len(g) < 40:
        print(f"{m}: only {len(g)} passages, need >= 40"); continue
    X = np.vstack([h.values, g.values]); y = np.r_[np.ones(len(h)), np.zeros(len(g))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
                          X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    d = (g.mean() - h.mean()); z = d / (h.std() + 0.05)
    top = z.abs().sort_values(ascending=False).index[:5]
    rare_h = tr.text[tr.model == m].str.contains(RARE).mean(); rare_n = new.text[new.model == m].str.contains(RARE).mean()
    print(f"{m:24s} n {len(g):4d}  AUC {roc_auc_score(y, p):.3f}  rare chars {rare_n:.2f} (host {rare_h:.2f})  | " +
          ", ".join(f"{k} {g[k].mean():.2f} vs {h[k].mean():.2f}" for k in top))
