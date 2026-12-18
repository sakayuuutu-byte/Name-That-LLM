"""Stage 0 of plan B: which generation protocol gives text closest to the host's, per model?

For every (model, group of pool rows) the host's 150 train passages of that model are compared with up to 300 pool rows
of the group on topic-free style features (stage0/style.py): a logistic regression host-vs-group, 5-fold, AUC.
AUC 0.5 = the style cannot tell the group from the host (perfectly host-like); 1.0 = always told apart.
Groups: source dataset, generation reasoning setting, route. Also lists the features that differ most.
    python stage0/exp33_hostlike_protocol.py POOL.parquet train.csv OUT_DIR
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

POOL, TRAIN, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
train = pd.read_csv(TRAIN)
cols = ["id", "text", "model", "source_dataset", "gen_reasoning", "gen_route", "gen_date", "flag_kb_proxy_after_ruling"]
pool = pd.read_parquet(POOL, columns=cols)
pool = pool[pool.model.isin(train.model.unique()) & pool.text.notna()]
pool["r"] = rng.random(len(pool))
samp = pool.sort_values("r").groupby(["model", "source_dataset"]).head(400).reset_index(drop=True)
print("pool sample", len(samp), flush=True)
FP = style.features(samp.text); FH = style.features(train.text)
F = list(FP.columns)


def auc(h, g):
    X = np.vstack([h, g]); yy = np.r_[np.ones(len(h)), np.zeros(len(g))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
    p = cross_val_predict(clf, X, yy, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(yy, p)


rows = []
for m in sorted(train.model.unique()):
    h = FH[train.model.values == m].values
    hm, hs = h.mean(0), h.std(0) + 1e-6
    sm = samp.model.values == m
    for key in ("source_dataset", "gen_reasoning", "gen_route"):
        vals = samp.loc[sm, key].fillna("").replace("", "(blank)")
        for v, idx in vals.groupby(vals).groups.items():
            if len(idx) < 60:
                continue
            idx = np.asarray(idx)[:300]
            g = FP.loc[idx].values
            dz = (g.mean(0) - hm) / hs
            top = np.argsort(-np.abs(dz))[:3]
            rows.append(dict(model=m, by=key, group=v, n=len(idx), auc=auc(h, g),
                             top_diff=", ".join(f"{F[k]} {dz[k]:+.2f}" for k in top)))
    print(m, flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "hostlike_by_group.csv"), index=False)
dz_all = []
for m in sorted(train.model.unique()):
    h = FH[train.model.values == m]; g = FP[samp.model.values == m]
    dz_all.append(((g.mean() - h.mean()) / (h.std() + 1e-6)).rename(m))
D = pd.DataFrame(dz_all)
D.to_csv(os.path.join(OUT, "pool_minus_host_z.csv"))
print("\n== best and worst source per model (AUC, lower = more host-like)")
for m, g in R[R.by == "source_dataset"].groupby("model"):
    g = g.sort_values("auc")
    print(f"{m:24s} sources {len(g):2d} | best {g.auc.iloc[0]:.3f} {g.group.iloc[0][:40]:40s} | median {g.auc.median():.3f} | worst {g.auc.iloc[-1]:.3f}")
print("\n== by reasoning setting / route (models with >= 2 groups)")
for key in ("gen_reasoning", "gen_route"):
    for m, g in R[R.by == key].groupby("model"):
        if len(g) >= 2:
            print(f"{key:14s} {m:24s} " + " | ".join(f"{r.group[:22]}:{r.auc:.3f}(n{r.n})" for r in g.sort_values('auc').itertuples()))
print("\n== features where the whole pool differs most from the host (pool - host, in host SDs)")
for m in D.index:
    s = D.loc[m]; top = s.abs().sort_values(ascending=False).index[:4]
    print(f"{m:24s} " + ", ".join(f"{k} {s[k]:+.2f}" for k in top))
