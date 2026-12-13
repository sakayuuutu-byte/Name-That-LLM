"""Per-class recall of the stack (+GLM features, +0.2 late 27B) and its main confusions."""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
from sklearn.metrics import confusion_matrix
tr, labels, y, lps, pb = load()
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
z = stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, folds(tr, 0)) + 0.2 * lps['q38r4__oof']
cm = confusion_matrix(y, z.argmax(1)); rec = cm.diagonal() / cm.sum(1)
print(f'BA {rec.mean():.4f}')
for i in np.argsort(rec):
    off = cm[i].copy(); off[i] = 0; j = off.argsort()[::-1][:2]
    print(f'{labels[i]:24s} recall {rec[i]:.2f}   -> {labels[j[0]]} {off[j[0]]}, {labels[j[1]]} {off[j[1]]}')
fam = np.array([l.split('-')[0] for l in labels])
print('family-level accuracy:', (fam[y] == fam[z.argmax(1)]).mean().round(3))
