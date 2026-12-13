"""How much does GLM likelihood gain as coverage grows? (notebook reads only the top 40%)
Rows are ranked by the stacker's GLM-likeness (p glm-5.3 + p glm-5.3-flash + p claude-fable-5),
as the notebook's queue does; the GLM-fused prediction is used on the top c% only."""
import sys, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
tr, labels, y, lps, pb = load()
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
P = pb['chatc'][cols].values.astype(float)
tgt = [labels.index(l) for l in ('glm-5.3', 'glm-5.3-flash', 'claude-fable-5')]
res = {}
for seed in range(3):
    F = folds(tr, seed)
    base = stack_oof(S, y, F); fused = stack_oof(np.hstack([S, P]), y, F)
    order = np.argsort(-np.exp(base[:, tgt]).sum(1))
    for c in (0, .2, .3, .4, .5, .6, .8, 1.0):
        sel = order[:int(round(c * len(y)))]
        z = base.copy(); z[sel] = fused[sel]
        res.setdefault(c, []).append(BA(y, z.argmax(1)))
    # which classes need the coverage? recall of the 3 targets at 40% vs 100%
print('coverage  BA (mean of 3 fold shuffles)')
for c, v in res.items(): print(f'{c:5.0%}    {np.mean(v):.4f}   (+{np.mean(v)-np.mean(res[0]):.4f})')
glm_rows = np.isin(y, tgt); print('share of true glm/flash/fable rows in train:', glm_rows.mean().round(3))
print('share of them inside top 40% of the queue:', np.isin(np.where(glm_rows)[0], order[:int(.4*len(y))]).mean().round(3))
