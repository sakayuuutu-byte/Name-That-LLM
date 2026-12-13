"""Robust candidates: (a) cross-fitted per-class offsets (mix-independent alternative to Sinkhorn),
(b) weight of the late 27B reader. Scored on even and uneven test mixes, full and thin prompts."""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
F = folds(tr, 0)
base = log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F))
late = lps['q38r4__oof']

def offsets_crossfit(z, iters=100):
    """per-class log-offsets learned by Sinkhorn on the other folds' rows, applied to the held-out fold"""
    out = z.copy()
    for a, b in F:
        za = z[a]; t = sinkhorn(za, iters)
        off = np.median(t - log_softmax(za), axis=0)   # column shift Sinkhorn applied on train folds
        out[b] = z[b] + off
    return out

def show(name, z):
    r = robust_eval(tr, y, lambda idx: z[idx].argmax(1), draws=20)
    print(f'{name:28s} ' + '  '.join(f'm{m}/a{a}:{v:.4f}' for (m, a), v in r.items()))

show('stack+GLM', base)
show('  + cross-fitted offsets', offsets_crossfit(base))
for w in (0.1, 0.2, 0.3, 0.5):
    show(f'  + {w} x late 27B', base + w * log_softmax(late))
show('  + 0.2 late + offsets', offsets_crossfit(base + 0.2 * log_softmax(late)))
