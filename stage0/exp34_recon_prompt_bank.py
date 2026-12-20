"""exp34: do passages written on the host's own (reconstructed) prompts look more host-like?

Free test of stage 1's question ("the prompt bank matters, not the template") with an existing set:
markbarney/ntl-matched-passages-four-models = 4 labels, one passage per reconstructed train prompt, first-party routes.
Compare its host-likeness AUC (stage0/style.py features, same judge as hostlike_check.py) with Open Pool passages of
the same labels on OTHER prompts, same n, 10 resamples; all pool sources and the first-party-route sources separately.
    python stage0/exp34_recon_prompt_bank.py MB_passages.csv POOL.parquet
"""
import sys, os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__)); import style

mb = pd.read_csv(sys.argv[1]); pool = pd.read_parquet(sys.argv[2], columns=["text", "model", "source_dataset", "gen_route", "flag_near_train_prompt"])
pool = pool[~pool.source_dataset.str.contains("markbarney") & ~pool.flag_near_train_prompt]
tr = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "train.csv"))
FH = style.features(tr.text)

def auc(h, g):
    X = np.vstack([h, g]); y = np.r_[np.ones(len(h)), np.zeros(len(g))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
                          X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

FIRST = {"gemini-3.7-flash": "vertex|google", "gemini-3.8-flash": "vertex|google", "kimi-k3": "moonshot", "qwen3.8-max": "alibaba"}
KEYS = ["we_our", "you_your", "sent_len", "semicolon", "not_x_but", "digit", "paren", "em_dash"]
rows = []
for m in sorted(mb.model.unique()):
    H = FH[tr.model.values == m]; g = mb[mb.model == m]; G = style.features(g.text); n = len(g)
    a_mb = auc(H.values, G.values)
    out = {"model": m, "n": n, "AUC recon-prompts": round(a_mb, 3)}
    for name, sub in [("pool all", pool[pool.model == m]),
                      ("pool first-party", pool[(pool.model == m) & pool.gen_route.fillna("").str.lower().str.contains(FIRST[m])])]:
        if len(sub) < n:
            out[name] = None; continue
        a = [auc(H.values, style.features(sub.text.sample(n, random_state=s)).values) for s in range(10)]
        out[name] = f"{np.mean(a):.3f} ± {np.std(a):.3f}"
    rows.append(out)
    print(f"{m}: " + ", ".join(f"{k} host {H[k].mean():.2f} recon {G[k].mean():.2f} pool {style.features(pool[pool.model == m].text.sample(min(2000, (pool.model == m).sum()), random_state=0))[k].mean():.2f}" for k in KEYS if k in H))
print(pd.DataFrame(rows).to_string(index=False))
