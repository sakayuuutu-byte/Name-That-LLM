"""exp23: which pool rows were written the way the host wrote its passages? (H6 generalised to all 18 classes)

For each class and each provenance subset (source_dataset x gen_reasoning, >= MIN rows after the reader's filters),
train "this class vs the rest" on that subset as positives (N_POS rows) against a fixed negative sample, and score
AUC on the 2,699 host train rows. A subset that matches the host's generation setting scores high; one written under
a different system prompt / reasoning level / route scores low. Baseline per class: the same N_POS drawn from all subsets.

    python cv/exp23_provenance_audit.py POOL.parquet train.csv OUT.csv
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

POOL, TRAIN, OUT = sys.argv[1:4]
N_POS, N_NEG, MIN = 600, 250, 300
train = pd.read_csv(TRAIN)
LABELS = sorted(train.model.unique())
pool = pd.read_parquet(POOL, columns=["text", "model", "source_dataset", "gen_reasoning", "flag_near_train_prompt",
                                      "flag_train_prompt_regen", "flag_kb_proxy_after_ruling", "max_sim_train_prompt", "max_cos_train"])
keep = pool.model.isin(LABELS) & pool.text.notna()
for f in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"):
    keep &= ~pool[f].fillna(False).astype(bool)
keep &= (pool.max_sim_train_prompt.fillna(0) < 0.20) & (pool.max_cos_train.fillna(0) < 0.90) & ~pool.text.isin(set(train.text))
pool = pool[keep].reset_index(drop=True)
pool["subset"] = pool.source_dataset.fillna("?") + " | " + pool.gen_reasoning.fillna("").replace("", "?")
print(f"pool after filters {len(pool)}", flush=True)

rng = np.random.default_rng(0)
neg_idx = {c: rng.permutation(np.where(pool.model == c)[0])[:N_NEG] for c in LABELS}
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150000, sublinear_tf=True)
fit_idx = np.concatenate([rng.permutation(np.where(pool.model == c)[0])[:800] for c in LABELS])
vec.fit(pd.concat([pool.text.iloc[fit_idx], train.text]))
Xt = vec.transform(train.text)
cache = {}


def X(idx):
    miss = [i for i in idx if i not in cache]
    if miss:
        for i, row in zip(miss, vec.transform(pool.text.iloc[miss])):
            cache[i] = row
    from scipy.sparse import vstack
    return vstack([cache[i] for i in idx])


rows = []
for c in LABELS:
    yt = (train.model == c).to_numpy()
    neg = np.concatenate([neg_idx[o] for o in LABELS if o != c])
    allpos = np.where(pool.model == c)[0]
    cands = {"ALL (mixed)": allpos}
    for s, g in pool.iloc[allpos].groupby("subset").groups.items():
        if len(g) >= MIN:
            cands[s] = np.asarray(g)
    for s, pos in cands.items():
        t0 = time.time()
        pos = rng.permutation(pos)[:N_POS]
        idx = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(X(list(idx)), y)
        auc = roc_auc_score(yt, clf.decision_function(Xt))
        rows.append(dict(model=c, subset=s, n_avail=int((pool.model == c).sum() if s.startswith("ALL") else (pool.subset[pool.model == c] == s).sum()),
                         n_pos=len(pos), auc=round(auc, 4)))
        print(f"{c:24s} {s[:70]:70s} n={rows[-1]['n_avail']:6d}  AUC {auc:.3f}  ({time.time() - t0:.0f}s)", flush=True)

r = pd.DataFrame(rows)
base = r[r.subset.str.startswith("ALL")].set_index("model").auc
r["d_auc"] = (r.auc - r.model.map(base)).round(4)
r.sort_values(["model", "auc"], ascending=[True, False]).to_csv(OUT, index=False)
print("\nper class: mixed baseline, best and worst subset")
for c, g in r[~r.subset.str.startswith("ALL")].groupby("model"):
    g = g.sort_values("auc")
    print(f"{c:24s} mixed {base[c]:.3f} | best {g.auc.iloc[-1]:.3f} {g.subset.iloc[-1][:55]:55s} | worst {g.auc.iloc[0]:.3f} {g.subset.iloc[0][:45]}")
