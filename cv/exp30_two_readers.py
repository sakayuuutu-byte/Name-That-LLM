"""exp30: our two own readers together (Qwen plan-B + Mistral plan-B) on a fixed base: B + w1*R1 + w2*R2, nested weights.
    python cv/exp30_two_readers.py STACK_OOF.npz R1_train_lp.npz R2_train_lp.npz
"""
import sys, itertools, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
z = np.load(sys.argv[1]); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
ours = log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F))
def rd(p):
    r = np.load(p); pos = {str(i): k for k, i in enumerate(r['ids'])}; return r['lp'][[pos[str(i)] for i in tr.id]].astype(float)
R1, R2 = rd(sys.argv[2]), rd(sys.argv[3])
W = [0, 0.05, 0.1, 0.15, 0.2]
for name, B in (('tbn stack', log_softmax(z['lp'].astype(float))), ('our stack+GLM', ours)):
    g = {(a, b): B + a * R1 + b * R2 for a, b in itertools.product(W, W)}
    nest = np.zeros_like(B); picks = []
    for a, b in F:
        w = max(g, key=lambda w: BA(y[a], g[w][a].argmax(1))); picks.append(w); nest[b] = g[w][b]
    top = sorted(g, key=lambda w: -BA(y, g[w].argmax(1)))[:4]
    print(f'{name}: base {BA(y, B.argmax(1)):.4f} | best fixed ' + ' '.join(f'{w}:{BA(y, g[w].argmax(1)):.4f}' for w in top) +
          f' | nested {BA(y, nest.argmax(1)):.4f} picks {picks}')
    r0 = robust_eval(tr, y, lambda idx: B[idx].argmax(1), draws=20)
    for w in ((0.1, 0), (0, 0.1), (0.1, 0.1), (0.15, 0.15)):
        rr = robust_eval(tr, y, lambda idx, w=w: g[w][idx].argmax(1), draws=20)
        print(f'   w {w}: BA {BA(y, g[w].argmax(1)) - BA(y, B.argmax(1)):+.4f} robust ' + '  '.join(f'm{m}/a{al}:{rr[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in rr))
