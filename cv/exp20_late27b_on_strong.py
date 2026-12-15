"""exp20: does siddhantrajhans' late Qwen3.8-27B reader (q38r4, weights public, Apache-2.0) still add on a strong base?
Bases: tbn12321's stack OOF (LB 0.758) and our local stack (+GLM). Weight w nested (picked on 4 folds), robust conditions.
    python cv/exp20_late27b_on_strong.py STACK_OOF.npz
"""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
z = np.load(sys.argv[1], allow_pickle=False); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
late = log_softmax(lps['q38r4__oof']); print(f'late 27B alone {BA(y, late.argmax(1)):.4f}')
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
ours = log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F))
W = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
for name, B in (('tbn stack', log_softmax(z['lp'].astype(float))), ('our stack+GLM', ours)):
    g = {w: B + w * late for w in W}
    nest = np.zeros_like(B); picks = []
    for a, b in F:
        w = max(W, key=lambda w: BA(y[a], g[w][a].argmax(1))); picks.append(w); nest[b] = g[w][b]
    print(f'{name}: ' + '  '.join(f'{w}:{BA(y, g[w].argmax(1)):.4f}' for w in W) + f'  | nested {BA(y, nest.argmax(1)):.4f} picks {picks}')
    for w in (0.1, 0.2):
        r = robust_eval(tr, y, lambda idx, w=w: g[w][idx].argmax(1), draws=20); r0 = robust_eval(tr, y, lambda idx: B[idx].argmax(1), draws=20)
        print(f'   w {w}: ' + '  '.join(f'm{m}/a{al}:{r[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in r))
