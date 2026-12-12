import sys, numpy as np; sys.path.insert(0,'cv')
from oofkit import *
tr,labels,y,lps,pb=load()
S=sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
F=folds(tr,0)
base=stack_oof(S,y,F)
# GLM likelihood features: add the 115 pb features (int4) to the stacker input
P=pb['chatc'].values.astype(float); P=np.nan_to_num(P)
glm=stack_oof(np.hstack([S,P]),y,F,C=0.05)
# simpler: only GLM-related difference features
cols=[c for c in pb['chatc'].columns if c.split(':')[1] in('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
P2=pb['chatc'][cols].values.astype(float)
glm2=stack_oof(np.hstack([S,P2]),y,F,C=0.1)
late=lps['q38r4__oof']
for name,z in [('stacker',base),('+GLM115',glm),('+GLM sel',glm2),('+GLM sel +0.2*27B',glm2+0.2*late)]:
    print(f'\n## {name}: full OOF BA {BA(y,z.argmax(1)):.4f}')
    for it in [0,3,100]:
        r=robust_eval(tr,y,lambda idx: sinkhorn(z[idx],it).argmax(1))
        print(f'  sinkhorn {it:3d}: '+'  '.join(f'm{m}/a{a}:{v:.4f}' for (m,a),v in r.items()))
