"""exp29: family likelihood features (reader/pc_family_lm.py) - do same-company open models (Gemma, gpt-oss) add information?
    python cv/exp29_family_lm.py FEATURE_DIR REF_NAME STACK_OOF.npz
FEATURE_DIR holds features_<name>.csv; REF_NAME is the neutral reference scorer (e.g. qwen3_17b). For every other scorer
the difference to the reference is added as well.
Reports: (a) what the features alone know: one-vs-rest AUC per family / label, and within-family AUC;
(b) whether they add to a stack: re-stacked with and without them, on tbn12321's stack and on our stack + GLM (+ robust).
"""
import sys, glob, os, numpy as np, pandas as pd; sys.path.insert(0, 'cv')
from oofkit import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

d, ref, stack = sys.argv[1], sys.argv[2], sys.argv[3]
tr, labels, y, lps, pb = load()
z = np.load(stack); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
cols = ['lp_mean', 'lp_std', 'lp_q10', 'lp_q25', 'lp_q50', 'ent_mean', 's_mean', 's_std', 'logrank_mean', 'top1', 'bpc']
fe = {os.path.basename(f)[9:-4]: pd.read_csv(f, dtype={'id': str}).set_index('id').loc[tr.id] for f in sorted(glob.glob(f'{d}/features_*.csv'))}
assert ref in fe, f'reference {ref} not in {list(fe)}'
blocks = {}
for n, f in fe.items():
    blocks[n] = f[cols].values.astype(float)
    if n != ref:
        blocks[f'{n}-{ref}'] = f[cols].values.astype(float) - fe[ref][cols].values.astype(float)
fam = lambda l: l.split('-')[0].split('.')[0].replace('qwen3', 'qwen')
FAM = np.array([fam(l) for l in labels]); yf = FAM[y]
print('families:', {f: int((yf == f).sum()) for f in np.unique(yf)})


def oof_proba(X, target):
    P = np.zeros((len(target), len(np.unique(target))))
    for a, b in F:
        sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000).fit(sc.transform(X[a]), target[a])
        P[b] = m.predict_proba(sc.transform(X[b]))
    return P, sorted(np.unique(target))


print('\n(a) features alone, prompt-grouped OOF')
for name, X in list(blocks.items()) + [('all', np.hstack(list(blocks.values())))]:
    P, cl = oof_proba(X, yf)
    fam_auc = {c: roc_auc_score(yf == c, P[:, i]) for i, c in enumerate(cl)}
    Pl, _ = oof_proba(X, y)
    within = {}
    for f in ('gemini', 'gpt', 'claude'):
        m = yf == f; ks = [i for i, l in enumerate(labels) if FAM[i] == f]
        within[f] = np.mean([roc_auc_score(y[m] == k, Pl[m][:, k]) for k in ks])
    print(f'{name:28s} label BA {BA(y, Pl.argmax(1)):.3f} | family AUC ' + ' '.join(f'{c}:{v:.3f}' for c, v in fam_auc.items())
          + ' | within-family AUC ' + ' '.join(f'{c}:{v:.3f}' for c, v in within.items()))

Xf = np.hstack(list(blocks.values()))
from scipy.optimize import minimize


def offset_fit(B, X, yy, lam):
    """W for log_softmax(B + X W): B fixed (the stack's OOF log-probs), log-loss + lam * |W|^2 (as in the top pipelines' fusions)"""
    n, k = X.shape[0], B.shape[1]
    Y = np.eye(k)[yy]
    def f(w):
        W = w.reshape(X.shape[1], k); Z = log_softmax(B + X @ W)
        g = X.T @ (np.exp(Z) - Y) / n + 2 * lam * W
        return -(Y * Z).sum() / n + lam * (W ** 2).sum(), g.ravel()
    return minimize(f, np.zeros(X.shape[1] * k), jac=True, method='L-BFGS-B', options=dict(maxiter=500)).x.reshape(X.shape[1], k)


def offset_oof(B, X, lam):
    out = np.zeros_like(B)
    for a, b in F:
        sc = StandardScaler().fit(X[a]); W = offset_fit(B[a], sc.transform(X[a]), y[a], lam)
        out[b] = log_softmax(B[b] + sc.transform(X[b]) @ W)
    return out


print('\n(b) offset fusion on a fixed stack: log_softmax(B + X W), nested over lam')
T = log_softmax(z['lp'].astype(float))
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
gcols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
OURS = log_softmax(stack_oof(np.hstack([S, pb['chatc'][gcols].values.astype(float)]), y, F))
LAMS = [0.3, 0.1, 0.03, 0.01, 0.003]
for name, B0 in (('tbn stack', T), ('our stack+GLM', OURS)):
    G = {lam: offset_oof(B0, Xf, lam) for lam in LAMS}
    nest = np.zeros_like(B0); picks = []
    for a, b in F:
        lam = max(LAMS + [None], key=lambda l: BA(y[a], (B0 if l is None else G[l])[a].argmax(1))); picks.append(lam)
        nest[b] = (B0 if lam is None else G[lam])[b]
    print(f'{name}: base {BA(y, B0.argmax(1)):.4f} | ' + ' '.join(f'lam {l}: {BA(y, G[l].argmax(1)):.4f}' for l in LAMS)
          + f' | nested {BA(y, nest.argmax(1)):.4f} picks {picks}')
    best = max(LAMS, key=lambda l: BA(y, G[l].argmax(1))); B1 = G[best]
    r0 = robust_eval(tr, y, lambda idx: B0[idx].argmax(1), draws=20); r1 = robust_eval(tr, y, lambda idx: B1[idx].argmax(1), draws=20)
    print(f'   lam {best} robust ' + '  '.join(f'm{m}/a{al}:{r1[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in r1))
    print(f'   family errors {(FAM[B0.argmax(1)] != yf).mean():.3f} -> {(FAM[B1.argmax(1)] != yf).mean():.3f}; recall ' +
          ' '.join(f'{f}:{np.mean(B0.argmax(1)[yf == f] == y[yf == f]):.3f}->{np.mean(B1.argmax(1)[yf == f] == y[yf == f]):.3f}'
                   for f in ('gemini', 'gpt', 'claude', 'qwen')))
