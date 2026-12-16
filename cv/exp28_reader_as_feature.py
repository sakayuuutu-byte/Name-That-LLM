"""exp28: the PC-finished reader (host-train fine-tune, 4-bit) as an extra stacker input, not only as an added log-prob.
    python cv/exp28_reader_as_feature.py STACK_OOF.npz READER_train_lp.npz...
"""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
z = np.load(sys.argv[1]); fold = z['folds']
F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
X0 = np.hstack([S, pb['chatc'][cols].values.astype(float)])
base = log_softmax(stack_oof(X0, y, F))
r0 = robust_eval(tr, y, lambda idx: base[idx].argmax(1), draws=20)
print(f'our stack+GLM base {BA(y, base.argmax(1)):.4f}')
T = log_softmax(z['lp'].astype(float))
for path in sys.argv[2:]:
    r = np.load(path); pos = {str(i): k for k, i in enumerate(r['ids'])}
    R = r['lp'][[pos[str(i)] for i in tr.id]].astype(float)
    P = log_softmax(stack_oof(np.hstack([X0, R]), y, F))
    rr = robust_eval(tr, y, lambda idx: P[idx].argmax(1), draws=20)
    print(f'{path}: stack with reader as input {BA(y, P.argmax(1)):.4f} ({BA(y, P.argmax(1)) - BA(y, base.argmax(1)):+.4f})')
    print('   robust ' + '  '.join(f'm{m}/a{al}:{rr[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in rr))
