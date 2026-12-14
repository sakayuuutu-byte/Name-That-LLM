"""exp16 (H6): a light detector trained only on pool passages generated with the host's (likely) settings.

The Open Pool's own tables show Kimi-K3 pool passages look like the host's Kimi only when generated with reasoning
on (fidelity off 0.27 / default 0.62 / high 0.81). Readers were trained on every setting at once.
Here: char+word TF-IDF logistic detectors "kimi vs the 17 others", each trained on one Kimi setting (same size,
same negatives), scored on the host's train passages (never seen: the pool is deduplicated against train).
Then: does adding the best detector to the cross-fitted 5-reader stacker raise balanced accuracy?

usage: python cv/exp16_setting_matched.py POOL_PARQUET [LABEL] [SETTING_COLUMN]
"""
import sys
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __import__("os").path.dirname(__file__))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA, robust_eval

pool_path = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else "kimi-k3"
COL = sys.argv[3] if len(sys.argv) > 3 else "gen_reasoning"
N_POS, N_NEG_PER = 1600, 1200
rng = np.random.default_rng(0)

P = pd.read_parquet(pool_path, columns=["text", "model", COL, "source_dataset"])
P[COL] = P[COL].fillna("NA").replace("", "EMPTY")
pos = P[P.model == LABEL]
neg = P[P.model != LABEL].groupby("model", group_keys=False).apply(
    lambda d: d.sample(min(len(d), N_NEG_PER), random_state=0))
groups = {k: g for k, g in pos.groupby(COL) if len(g) >= 400}
groups["ALL (mixed)"] = pos
print(f"{LABEL}: settings with >=400 rows: { {k: len(g) for k, g in groups.items()} }")

tr, labels, y, lps, _ = load()
L = labels.index(LABEL)
yt = (y == L).astype(int)
confusers = pd.Series(y[(y != L)]).value_counts().index  # placeholder for ordering
v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=300000)
v2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=150000)
v1.fit(pd.concat([pos.text, neg.text]).sample(40000, random_state=0, replace=True))
v2.fit(pd.concat([pos.text, neg.text]).sample(40000, random_state=0, replace=True))
feat = lambda s: hstack([v1.transform(s), v2.transform(s)]).tocsr()
Xhost = feat(tr.text)
Xneg = feat(neg.text)

scores = {}
print(f"\nhost train: AUC {LABEL} vs rest, and vs each of its most similar authors")
for k, g in groups.items():
    gp = g.sample(min(len(g), N_POS), random_state=0)
    X = __import__("scipy.sparse", fromlist=["vstack"]).vstack([feat(gp.text), Xneg])
    yy = np.r_[np.ones(len(gp)), np.zeros(Xneg.shape[0])]
    clf = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(X, yy)
    s = clf.decision_function(Xhost); scores[k] = s
    per = {labels[j][:14]: roc_auc_score(np.r_[np.ones(yt.sum()), np.zeros((y == j).sum())],
                                         np.r_[s[yt == 1], s[y == j]]) for j in range(18) if j != L}
    worst = sorted(per.items(), key=lambda kv: kv[1])[:4]
    print(f"  {k:<12} n={len(gp):5d}  AUC vs rest {roc_auc_score(yt, s):.3f}   hardest: "
          + ", ".join(f"{a} {b:.2f}" for a, b in worst))

# fusion: stacker log-probs + w * standardized detector score on the LABEL column; w picked inside folds (nested)
X = sum(lps[f"{m}__stage1_on_train"] for m in MEMBERS)  # same base as exp10
np.savez(f"/tmp/exp16_{LABEL}_{COL}.npz", **{k.replace(" ", "_"): v for k, v in scores.items()})
print(f"\nfusion into the cross-fitted 5-reader stacker ({LABEL} column += w * z(detector)); 3 fold seeds")
for k in list(scores) + ["none"]:
    res = []
    for seed in range(3):
        fl = folds(tr, seed)
        base = stack_oof(X, y, fl)
        if k == "none":
            z = base
        else:
            d = (scores[k] - scores[k].mean()) / scores[k].std()
            z = base.copy()
            for a, b in fl:  # choose w on the training folds only
                ws = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
                best = max(ws, key=lambda w: BA(y[a], (base[a] + w * d[a][:, None] * (np.arange(18) == L)).argmax(1)))
                z[b] = base[b] + best * d[b][:, None] * (np.arange(18) == L)
        pred = z.argmax(1)
        rec = (pred[y == L] == L).mean()
        rob = robust_eval(tr, y, lambda idx: z[idx].argmax(1), alphas=(None, 1), m_per_prompt=(3,), draws=10, seed=seed)
        res.append((BA(y, pred), rec, rob[(3, None)], rob[(3, 1)]))
    r = np.mean(res, 0)
    print(f"  {k:<12} BA {r[0]:.4f}  {LABEL} recall {r[1]:.3f}   m3 even {r[2]:.4f}  m3 uneven {r[3]:.4f}")
