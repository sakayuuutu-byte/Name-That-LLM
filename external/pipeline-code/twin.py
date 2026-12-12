#!/usr/bin/env python3
# Prompt-cluster centring (the community's "centred twin") of the final log-probs. Test passages are clustered by
# content (TF-IDF over non-stop words, cosine distance, average linkage, cut at th). Inside a cluster of 2 to 18 passages,
# a row's log-probs minus the cluster mean (plus the mean over all rows) cancel what the cluster shares and keep what
# separates its authors; this twin is added to the blend with weight t. The final entry sets t to 0 (centring off).
import numpy as np

def content_clusters(texts, th=0.9):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = [str(t) for t in texts]
    if len(texts) < 2:
        return np.ones(len(texts), dtype=int)
    try:
        X = TfidfVectorizer(stop_words='english', sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    except ValueError:
        return np.arange(1, len(texts) + 1)
    D = np.clip(1.0 - (X @ X.T).toarray(), 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), th, criterion='distance')

def twin_adjust(B, texts, th=0.9, t=1.0, lo=2, hi=18):
    B = np.asarray(B, dtype=np.float64)
    g = content_clusters(texts, th)
    sz = np.bincount(g)[g]
    rows = (sz >= lo) & (sz <= hi)
    T = B.copy()
    mu = B.mean(0)
    for k in np.unique(g[rows]):
        i = g == k
        T[i] = B[i] - B[i].mean(0) + mu
    print('twin: %d clusters, %d of %d rows in clusters of %d to %d, cluster size median %.0f' % (len(np.unique(g)), rows.sum(), len(B), lo, hi, np.median(sz)), flush=True)
    return B + t * T
