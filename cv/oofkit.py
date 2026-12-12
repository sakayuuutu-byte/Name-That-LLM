"""Local CV harness on the public pipeline OOF files (external/pipeline-code).

All learned steps are cross-fitted on prompt-grouped folds (no leakage).
`robust_eval` scores predictions under test-like conditions: few passages per
prompt and an uneven model mix (Dirichlet), since the host says public/private mixes differ.
"""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "external", "pipeline-code")
MEMBERS = ["q14_seth", "q38_mix", "q25_v5e2", "q14_gfl", "q8_mix"]


def load():
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"))
    lps, labels = {}, None
    for f in sorted(glob.glob(os.path.join(EXT, "oof__*.npz"))):
        z = np.load(f)
        name = os.path.basename(f)[5:-4]
        s = pd.DataFrame(z["lp"], index=z["ids"]).loc[tr.id].values
        labels = list(z["labels"]) if labels is None else labels
        assert list(z["labels"]) == labels
        lps[name] = s.astype(np.float64)
    y = tr.model.map({l: i for i, l in enumerate(labels)}).values
    pb = {os.path.basename(f)[9:-8]: pd.read_parquet(f).loc[:, lambda d: d.columns != "id"].set_index(
              pd.read_parquet(f)["id"] if "id" in pd.read_parquet(f) else pd.read_parquet(f).index).loc[tr.id]
          for f in glob.glob(os.path.join(EXT, "pb_train_*.parquet"))}
    return tr, labels, y, lps, pb


def folds(tr, seed, k=5):
    g = tr.prompt_id.values
    u = np.unique(g); rng = np.random.default_rng(seed); perm = dict(zip(u, rng.permutation(len(u))))
    return list(GroupKFold(k).split(tr, groups=[perm[x] for x in g]))


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def stack_oof(X, y, fold_list, C=0.1):
    out = np.zeros((len(y), 18))
    for a, b in fold_list:
        sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(sc.transform(X[a]), y[a])
        out[b] = m.predict_log_proba(sc.transform(X[b]))
    return out


def sinkhorn(z, iters):
    z = log_softmax(z); t = np.log(len(z) / z.shape[1])
    for _ in range(iters):
        m = z.max(0, keepdims=True)
        z = z - (m + np.log(np.exp(z - m).sum(0, keepdims=True))) + t
        z = log_softmax(z)
    return z


def robust_eval(tr, y, score_fn, alphas=(None, 5, 1), m_per_prompt=(18, 3), draws=20, seed=0):
    """score_fn(idx) -> predicted labels for rows idx (may use row subsets, e.g. for Sinkhorn).
    Returns {(m, alpha): mean BA}. alpha None = even mix."""
    rng = np.random.default_rng(seed); gidx = list(tr.groupby("prompt_id").indices.values())
    res = {}
    for m in m_per_prompt:
        for al in alphas:
            sc = []
            for _ in range(draws if (m < 18 or al is not None) else 1):
                keep = np.ones(18) if al is None else rng.dirichlet([al] * 18)
                keep = keep / keep.max()
                idx = np.concatenate([rng.choice(v, min(m, len(v)), replace=False) for v in gidx])
                idx = idx[rng.random(len(idx)) < keep[y[idx]]]
                sc.append(BA(y[idx], score_fn(idx)))
            res[(m, al)] = float(np.mean(sc))
    return res
