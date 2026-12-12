# ==== Cell 3: TF-IDF ensemble + prompt-group Hungarian assignment ====
# Paste this after the UltraBERT cell (uses `test`, `P`, `labels`).
import numpy as np, pandas as pd, glob
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import AgglomerativeClustering

W_BERT, W_TFIDF = 0.7, 0.3   # ensemble weights (geometric mean)
USE_ASSIGN = True            # one-to-one model assignment within each prompt group

import os
TRAIN = [p for p in ["/kaggle/input/competitions/name-that-llm/train.csv",
                     "/kaggle/input/name-that-llm/train.csv", "data/train.csv", "train.csv"] if os.path.exists(p)][0]
train = pd.read_csv(TRAIN)

# --- 1. TF-IDF + LR probabilities (char habits + phrasing habits) ---
v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False)
v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False,
                     token_pattern=r"(?u)\b\w+\b|[^\w\s]")
Xa = hstack([v1.fit_transform(train.text), v2.fit_transform(train.text)]).tocsr()
Xb = hstack([v1.transform(test.text), v2.transform(test.text)]).tocsr()
lr = LogisticRegression(C=10, max_iter=3000).fit(Xa, train.model)
P_tfidf = lr.predict_proba(Xb)
P_tfidf = P_tfidf[:, [list(lr.classes_).index(l) for l in labels]]  # align columns to UltraBERT order

# --- 2. geometric-mean ensemble ---
logp = W_BERT * np.log(np.clip(P, 1e-9, 1)) + W_TFIDF * np.log(np.clip(P_tfidf, 1e-9, 1))

# --- 3. recover prompt groups by topic clustering, then Hungarian per group ---
def cluster_prompts(texts, n_models):
    k = round(len(texts) / n_models)
    if k <= 1:
        return np.zeros(len(texts), int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2,
                        max_df=0.05 if len(texts) > 500 else 1.0).fit_transform(texts)
    return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X.toarray())

n_cls = logp.shape[1]
pred = logp.argmax(1)
if USE_ASSIGN:
    groups = cluster_prompts(test.text.tolist(), n_cls)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        reps = int(np.ceil(len(idx) / n_cls))  # oversized clusters may reuse a model
        r, c = linear_sum_assignment(-np.tile(logp[idx], (1, reps)))
        pred[idx[r]] = c % n_cls
    print("groups:", len(np.unique(groups)), "changed vs argmax:", (pred != logp.argmax(1)).mean())

sub = pd.DataFrame({"id": test["id"], "model": np.array(labels)[pred]})
sub.to_parquet("submission.parquet", index=False)
print(sub.head(), sub.model.value_counts(), sep="\n")
