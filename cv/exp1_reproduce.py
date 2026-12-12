import sys, numpy as np; sys.path.insert(0,'cv')
from oofkit import *
tr,labels,y,lps,pb=load()
print('pb sets', {k:v.shape for k,v in pb.items()})
for k,v in lps.items(): print(f'{k:28s} BA {BA(y,v.argmax(1)):.4f}')
S=[lps[f'{m}__stage1_on_train'] for m in MEMBERS]
print('plain sum', BA(y,sum(S).argmax(1)))
X=np.hstack(S)
sc=[BA(y,stack_oof(X,y,folds(tr,s)).argmax(1)) for s in range(3)]
print('stacker (concat, C0.1)', np.round(sc,4), np.mean(sc))
Xs=sum(S)
sc=[BA(y,stack_oof(Xs,y,folds(tr,s)).argmax(1)) for s in range(3)]
print('stacker (sum, C0.1)', np.round(sc,4), np.mean(sc))
