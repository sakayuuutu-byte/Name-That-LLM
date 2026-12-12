"""Post-processing for Name That LLM.

Each prompt in train was answered once by each of the 18 models, so within a
prompt group the labels form a permutation. We recover prompt groups in the
test set by topic clustering and solve a Hungarian assignment per group.

Local CV (GroupKFold by prompt, TF-IDF+LR): argmax 34.3% -> clustered Hungarian 43.8%.

Usage in the UltraBERT inference notebook (after you have `probs`, shape
(n_test, 18), columns ordered as `classes`):

    from ntl_post import ensemble, assign_by_prompt
    probs = ensemble([bert_probs, tfidf_probs], weights=[0.7, 0.3])
    test["model"] = assign_by_prompt(test["text"], probs, classes)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer


def ensemble(prob_list, weights=None):
    """Geometric-mean ensemble of probability matrices (same column order!)."""
    weights = weights or [1.0] * len(prob_list)
    logp = sum(w * np.log(np.clip(p, 1e-9, 1)) for p, w in zip(prob_list, weights))
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def cluster_prompts(texts, n_models=18):
    """Group texts that answer the same prompt (topic clustering)."""
    texts = list(texts)
    if len(texts) < 2:
        return np.zeros(len(texts), int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2,
                        max_df=0.05 if len(texts) > 500 else 1.0).fit_transform(texts)
    k = max(1, round(len(texts) / n_models))
    if k == 1:
        return np.zeros(len(texts), int)
    return AgglomerativeClustering(n_clusters=k, metric="cosine",
                                   linkage="average").fit_predict(X.toarray())


def assign_by_prompt(texts, probs, classes, groups=None):
    """Return labels with at most ~one of each model per prompt group."""
    n_cls = probs.shape[1]
    if groups is None:
        groups = cluster_prompts(texts, n_cls)
    logp = np.log(np.clip(probs, 1e-9, 1))
    pred = probs.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        reps = int(np.ceil(len(idx) / n_cls))  # oversized clusters allow repeats
        r, c = linear_sum_assignment(-np.tile(logp[idx], (1, reps)))
        pred[idx[r]] = c % n_cls
    return np.asarray(classes)[pred]
