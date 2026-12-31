"""exp45: host-likeness of Open Pool passages by generation recipe (gen_route x gen_reasoning), free.

For each target model and each recipe with >= 80 passages (flag_kb_proxy and near-train rows excluded), sample up to 300
and compute the host-vs-recipe AUC on the stage-0 style features (0.5 = indistinguishable). Tells which API settings
to copy before spending on generation.
    python stage0/exp45_pool_recipe_hostlike.py POOL.parquet train.csv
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

q = pd.read_parquet(sys.argv[1]); tr = pd.read_csv(sys.argv[2])
q = q[~q.flag_kb_proxy.fillna(False).astype(bool) & ~q.flag_kb_proxy_after_ruling.fillna(False).astype(bool)
      & ~q.flag_near_train_prompt.fillna(False).astype(bool) & ~q.flag_train_prompt_regen.fillna(False).astype(bool)]
q = q[q.gen_route.fillna('').str.contains('kaggle|benchmark', case=False) == False]
q["recipe"] = q.gen_route.fillna("").replace("", "?") + " | " + q.gen_reasoning.fillna("?").astype(str)
models = sys.argv[3].split(",") if len(sys.argv) > 3 else ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "claude-fable-5", "claude-opus-5", "claude-sonnet-5",
          "claude-opus-4-8", "claude-opus-4-6", "kimi-k3"]
FH = style.features(tr.text)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for m in models:
    h = FH[tr.model.values == m].values
    s = q[q.model == m]
    out = []
    for r, g in s.groupby("recipe"):
        if len(g) < 80:
            continue
        g = g.sample(min(300, len(g)), random_state=0)
        G = style.features(g.text).values
        X = np.vstack([h, G]); y = np.r_[np.ones(len(h)), np.zeros(len(G))]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
                              X, y, cv=cv, method="predict_proba")[:, 1]
        out.append((roc_auc_score(y, p), r, len(s[s.recipe == r]), g.text.str.contains("—").mean()))
    print(f"== {m} (host em-dash {tr.text[tr.model == m].str.contains('—').mean():.2f})")
    for auc, r, n, ed in sorted(out)[:8]:
        print(f"   AUC {auc:.3f}  n {n:6d}  em-dash {ed:.2f}  {r[:70]}")
    sys.stdout.flush()
