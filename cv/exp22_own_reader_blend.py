"""exp22: does our own reader (train_lp.npz from reader/train_reader.py; never saw these rows) add on a strong base?
Same frame as exp20: tbn12321's stack OOF and our local stack (+GLM); weight w nested over 5 folds; robust conditions.
    python cv/exp22_own_reader_blend.py STACK_OOF.npz READER_train_lp.npz [more train_lp.npz ...]
"""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
z = np.load(sys.argv[1], allow_pickle=False); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
ours = log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F))
W = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]
for path in sys.argv[2:]:
    r = np.load(path, allow_pickle=False)
    assert list(r['labels']) == list(labels)
    pos = {str(i): k for k, i in enumerate(r['ids'])}
    R = r['lp'][[pos[str(i)] for i in tr.id]].astype(float)
    print(f'== {path}\nreader alone {BA(y, R.argmax(1)):.4f}  (corr of argmax with tbn stack {np.mean(R.argmax(1) == z["lp"].argmax(1)):.3f})')
    for name, B in (('tbn stack', log_softmax(z['lp'].astype(float))), ('our stack+GLM', ours)):
        g = {w: B + w * R for w in W}
        nest = np.zeros_like(B); picks = []
        for a, b in F:
            w = max(W, key=lambda w: BA(y[a], g[w][a].argmax(1))); picks.append(w); nest[b] = g[w][b]
        print(f'{name}: ' + '  '.join(f'{w}:{BA(y, g[w].argmax(1)):.4f}' for w in W) + f'  | nested {BA(y, nest.argmax(1)):.4f} (base {BA(y, B.argmax(1)):.4f}) picks {picks}')
        for w in (0.1, 0.2):
            rr = robust_eval(tr, y, lambda idx, w=w: g[w][idx].argmax(1), draws=20); r0 = robust_eval(tr, y, lambda idx: B[idx].argmax(1), draws=20)
            print(f'   w {w}: ' + '  '.join(f'm{m}/a{al}:{rr[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in rr))
