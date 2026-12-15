"""exp18: blend check with tbn12321's public stack OOF (dataset tbn12321/ntl-stack-oof v2, CC0; their stack: OOF 0.797, LB 0.758).
Ours = the best local reconstruction of our lineage: 5-reader stacker + GLM likelihood features + 0.2 x late 27B (exp5, CV ~0.74).
Blend = convex weight w on log-softmax, w picked on 4 folds and scored on the 5th (nested), on tbn's own folds.
    python cv/exp18_tbn_blend.py /path/to/stack_oof.npz
"""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
z = np.load(sys.argv[1], allow_pickle=False)
assert list(z['labels']) == labels and list(z['ids']) == tr.id.tolist() and (z['y'] == y).all()
T = log_softmax(z['lp'].astype(np.float64)); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
O = log_softmax(log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F)) + 0.2 * log_softmax(lps['q38r4__oof']))
ba = lambda p: BA(y, p.argmax(1))
print(f'tbn alone {ba(T):.4f}   ours alone {ba(O):.4f}')
W = np.round(np.arange(0, 1.01, 0.05), 2)
grid = {w: (1 - w) * T + w * O for w in W}
print('in-sample curve (w = our share):', '  '.join(f'{w}:{ba(grid[w]):.4f}' for w in W[::2]))
nest = np.zeros_like(T); picks = []
for a, b in F:
    w = max(W, key=lambda w: BA(y[a], grid[w][a].argmax(1))); picks.append(w); nest[b] = grid[w][b]
print(f'nested blend {ba(nest):.4f}  (dBA vs tbn {ba(nest) - ba(T):+.4f}), weights picked {picks}')
# where do the two disagree, and who is right?
pt, po = T.argmax(1), O.argmax(1); d = pt != po
print(f'disagree on {d.mean():.3f} of rows: tbn right {(pt[d] == y[d]).mean():.3f}, ours right {(po[d] == y[d]).mean():.3f}')
for w in (0.1, 0.2, 0.3):
    r = robust_eval(tr, y, lambda idx, w=w: grid[w][idx].argmax(1), draws=20); r0 = robust_eval(tr, y, lambda idx: T[idx].argmax(1), draws=20)
    print(f'w {w}: ' + '  '.join(f'm{m}/a{al}:{r[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in r))
