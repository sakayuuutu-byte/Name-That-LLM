# ==== Cell 3: safe post-processing for balanced accuracy ====
# Paste after the UltraBERT cell (uses `test`, `P`, `labels`). Writes submission.parquet.
#
# Lessons from the discussion forum:
#  - Metric is balanced accuracy; hidden test ~4000 rows, uneven model mix, few passages per prompt.
#  - Hard Hungarian "one model per prompt" assignment HURTS on LB (0.60 -> 0.38 for us). Removed.
#  - Light cluster centring (w~0.25, strict cut) and partial Sinkhorn (1-3 iters) are the safe hedges.
# Turn on ONE step per submission and compare with the previous score.
import numpy as np, pandas as pd, os

SINKHORN_ITERS = 0   # step 1: try 2   (partial class balancing; 0 = off)
CENTER_W       = 0.0 # step 2: try 0.25 (subtract share of cluster-mean log-prob; 0 = off)
CENTER_THR     = 0.7 # cosine-distance cut for content clusters (lower = stricter = safer)
W_TFIDF        = 0.0 # step 3: try 0.1 (TF-IDF trained on train.csv only is weak, ~0.34 BA)

logp = np.log(np.clip(P, 1e-9, 1))

# --- optional: blend TF-IDF + LR (geometric mean) ---
if W_TFIDF > 0:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    TRAIN = [p for p in ["/kaggle/input/competitions/name-that-llm/train.csv",
                         "/kaggle/input/name-that-llm/train.csv", "data/train.csv", "train.csv"]
             if os.path.exists(p)][0]
    train = pd.read_csv(TRAIN)
    v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False)
    v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False,
                         token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xa = hstack([v1.fit_transform(train.text), v2.fit_transform(train.text)]).tocsr()
    Xb = hstack([v1.transform(test.text), v2.transform(test.text)]).tocsr()
    lr = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Xa, train.model)
    Pt = lr.predict_proba(Xb)[:, [list(lr.classes_).index(l) for l in labels]]  # align to UltraBERT order
    logp = (1 - W_TFIDF) * logp + W_TFIDF * np.log(np.clip(Pt, 1e-9, 1))

# --- optional: light centring inside content clusters (removes shared prompt/topic effect) ---
if CENTER_W > 0 and len(test) >= 50:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import AgglomerativeClustering
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(test.text).toarray()
    groups = AgglomerativeClustering(n_clusters=None, distance_threshold=CENTER_THR,
                                     metric="cosine", linkage="average").fit_predict(X)
    out = logp.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if 2 <= len(idx) <= 18:                     # skip singletons and over-merged clusters
            out[idx] = logp[idx] - CENTER_W * logp[idx].mean(0)
    sizes = np.bincount(groups)
    print("clusters used:", ((sizes >= 2) & (sizes <= 18)).sum(), "rows centred:",
          sizes[(sizes >= 2) & (sizes <= 18)].sum(), "/", len(test))
    logp = out

# --- optional: partial Sinkhorn (push every class toward equal total mass) ---
def sinkhorn(z, iters):
    z, target = z.copy(), np.log(len(z) / z.shape[1])
    for _ in range(iters):
        m = z.max(0, keepdims=True)
        z = z - (m + np.log(np.exp(z - m).sum(0, keepdims=True))) + target
        z = z - z.max(1, keepdims=True)
        z -= np.log(np.exp(z).sum(1, keepdims=True))
    return z

if SINKHORN_ITERS > 0:
    logp = sinkhorn(logp - logp.max(1, keepdims=True), SINKHORN_ITERS)

pred = logp.argmax(1)
print("changed vs UltraBERT argmax:", (pred != P.argmax(1)).mean())
sub = pd.DataFrame({"id": test["id"], "model": np.array(labels)[pred]})
sub.to_parquet("submission.parquet", index=False)
print(sub.head(), sub.model.value_counts(), sep="\n")
