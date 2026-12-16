"""exp31: the Gemini-only reader (reader/pc_gemini_reader.py) as a within-family re-ranker on a fixed stack.

The stack's total Gemini probability is kept; only the split among the 4 Gemini classes moves:
    within' = log_softmax(within + w * S)     (S = the reader's 4-class log-probs)
Nested w (chosen on 4 folds, applied to the 5th), plus the robust (test-shaped) check, on both stacks.
    python cv/exp31_gemini_specialist.py STACK_OOF.npz gemini_train_lp.npz
"""
import sys, numpy as np; sys.path.insert(0, 'cv')
from scipy.special import logsumexp
from oofkit import *
tr, labels, y, lps, pb = load()
labels = list(labels)
z = np.load(sys.argv[1]); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
r = np.load(sys.argv[2]); pos = {str(i): k for k, i in enumerate(r['ids'])}
S = r['lp'][[pos[str(i)] for i in tr.id]].astype(float)
G = [labels.index(l) for l in r['labels']]
gm = np.isin(y, G)
print(f'reader alone on train Gemini rows: BA {BA(y[gm], np.array(G)[S[gm].argmax(1)]):.4f} (4 classes, chance 0.25)')
S = S - S.mean(1, keepdims=True)

S_ = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
ours = log_softmax(stack_oof(np.hstack([S_, pb['chatc'][cols].values.astype(float)]), y, F))


def apply(B, w):
    out = B.copy(); fam = logsumexp(B[:, G], 1, keepdims=True)
    out[:, G] = fam + log_softmax(B[:, G] - fam + w * S)
    return out


W = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
for name, B in (('tbn stack', log_softmax(z['lp'].astype(float))), ('our stack+GLM', ours)):
    g = {w: apply(B, w) for w in W}
    nest = np.zeros_like(B); picks = []
    for a_, b_ in F:
        w = max(W, key=lambda w: BA(y[a_], g[w][a_].argmax(1))); picks.append(w); nest[b_] = g[w][b_]
    print(f'{name}: base {BA(y, B.argmax(1)):.4f} | ' + ' '.join(f'w{w}:{BA(y, g[w].argmax(1)):.4f}' for w in W) +
          f' | nested {BA(y, nest.argmax(1)):.4f} picks {picks}')
    rec = lambda P: ' '.join(f'{labels[k][7:10]}:{np.mean(P.argmax(1)[y == k] == k):.2f}' for k in G)
    print(f'   Gemini recall base {rec(B)} | w0.3 {rec(g[0.3])}')
    r0 = robust_eval(tr, y, lambda idx: B[idx].argmax(1), draws=20)
    for w in (0.2, 0.3, 0.5):
        rr = robust_eval(tr, y, lambda idx, w=w: g[w][idx].argmax(1), draws=20)
        print(f'   w {w}: robust ' + '  '.join(f'm{m}/a{al}:{rr[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in rr))
