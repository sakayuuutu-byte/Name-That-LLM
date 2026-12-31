"""exp46: host-likeness per model x request variant for stage1/out/recipe.csv (same 40 host prompts everywhere).
Also the pilot R rows (default request, earlier run) as reference.  python stage0/exp46_recipe_check.py train.csv
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage1", "out")
tr = pd.read_csv(sys.argv[1]); FH = style.features(tr.text)
r = pd.read_csv(os.path.join(H, "recipe.csv")); r = r[r.finish == "stop"]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("model              variant   n   AUC    em-dash(host)  words  $/passage")
r2 = r[~r.text.str.contains("—") & r.model.str.startswith("gemini")].assign(variant=lambda d: d.variant + "+nodash")
r = pd.concat([r, r2])
for (m, v), g in r.groupby(["model", "variant"]):
    if len(g) < 30:
        continue
    h = FH[tr.model.values == m].values; G = style.features(g.text).values
    X = np.vstack([h, G]); y = np.r_[np.ones(len(h)), np.zeros(len(G))]
    aucs = []
    for seed in range(10):
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
                              X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p))
    print(f"{m:18s} {v:14s} {len(g):3d}  {np.mean(aucs):.3f}  {g.text.str.contains('—').mean():.2f} ({tr.text[tr.model == m].str.contains('—').mean():.2f})"
          f"   {g.text.str.split().str.len().mean():5.0f}  {g.cost.mean():.4f}")
