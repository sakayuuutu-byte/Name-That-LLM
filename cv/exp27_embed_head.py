"""exp27: frozen small-embedding + linear head trained on host train only (CPU, no Kaggle GPU).
Cross-fitted on tbn12321's prompt folds; writes train_lp.npz files in the reader format for exp22.
    python cv/exp27_embed_head.py EMB.npz STACK_OOF.npz OUTDIR
"""
import sys, os, numpy as np; sys.path.insert(0, 'cv')
from oofkit import load, BA, log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
tr, labels, y, lps, pb = load()
E = np.load(sys.argv[1], allow_pickle=True); z = np.load(sys.argv[2]); fold = z['folds']; out = sys.argv[3]; os.makedirs(out, exist_ok=True)
assert list(E['ids']) == list(tr.id)
keys = [k for k in E.files if k != 'ids']
sets = {k: [k] for k in keys}
L = max(int(k[4:]) for k in keys if k.startswith('last'))
sets['all'] = keys
def oof(X, C):
    P = np.zeros((len(y), len(labels)))
    for k in range(5):
        a, b = fold != k, fold == k
        sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[a]), y[a])
        P[b] = m.predict_log_proba(sc.transform(X[b]))
    return P
for name, ks in sets.items():
    X = np.hstack([E[k].astype(np.float32) for k in ks])
    best = None
    for C in (0.003, 0.01, 0.03):
        P = oof(X, C); s = BA(y, P.argmax(1))
        print(f'{name:8s} C={C}: BA {s:.4f}', flush=True)
        if best is None or s > best[0]: best = (s, C, P)
    np.savez(os.path.join(out, f'{name}_train_lp.npz'), ids=tr.id.values.astype(str), lp=best[2], labels=np.array(labels, dtype=str))
    print(f'-> {name} best C {best[1]} BA {best[0]:.4f}  (C picked on full OOF: slightly optimistic)')
