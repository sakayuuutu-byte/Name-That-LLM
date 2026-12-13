"""Exact V1 features (lumibee/ntl-prefixb-full-115, the file the 0.734 notebook reads) vs the proxy 115 features.
Download: kaggle datasets download lumibee/ntl-prefixb-full-115 -> pass the folder as argv[1]."""
import sys, json, numpy as np, pandas as pd; sys.path.insert(0, 'cv')
from oofkit import *
D = sys.argv[1]
tr, labels, y, lps, pb = load()
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
ex = pd.read_parquet(f'{D}/paired_token_features.parquet').loc[tr.id]
spec = json.load(open(f'{D}/spec.json'))
E = np.nan_to_num(ex[spec['features_61']].values.astype(float))
# feature agreement: same-named columns in proxy vs exact
for k, P in pb.items():
    common = [c for c in ex.columns if c in P.columns]
    r = [np.corrcoef(ex[c].astype(float), P[c].astype(float))[0, 1] for c in common]
    print(f'proxy {k}: {len(common)} shared columns, median corr {np.nanmedian(r) if r else float("nan"):.3f}')
rows = {}
for seed in range(3):
    F = folds(tr, seed)
    cand = {'stacker': S, **{f'+proxy {k}': np.hstack([S, np.nan_to_num(P.values.astype(float))]) for k, P in pb.items()},
            '+exact61': np.hstack([S, E])}
    for n, X in cand.items():
        z = stack_oof(X, y, F, C=0.05 if X.shape[1] > 18 else 0.1)
        rows.setdefault(n, []).append((BA(y, z.argmax(1)), robust_eval(tr, y, lambda i: z[i].argmax(1), draws=10, seed=seed)))
for n, v in rows.items():
    full = np.mean([a for a, _ in v]); rob = {k: np.mean([r[k] for _, r in v]) for k in v[0][1]}
    print(f'{n:16s} full {full:.4f}  ' + '  '.join(f'm{m}/a{a}:{x:.4f}' for (m, a), x in rob.items()))
