import sys, numpy as np, pandas as pd
d=sys.argv[1]; lab_f=sys.argv[2]
z=np.load(f"{d}/fresh_members.npz",allow_pickle=True); ids=z['ids'].astype(str); LAB=z['labels'].astype(str)
lab=pd.read_csv(lab_f,dtype={'id':str}).set_index('id').loc[ids]; y=lab.model.values; S=lab.set.values
fl=np.load(f"{d}/final-logits-base.npz"); assert (fl['ids'].astype(str)==ids).all()
def rs(x): x=x-x.max(1,keepdims=True); e=np.exp(x); return e/e.sum(1,keepdims=True)
def ls(x): x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
mem=[k for k in z.files if k.startswith('lp__')]
def base(drop=(), share=0.7, twin=0.15):
    terms=[z[k].astype(np.float64) for k in mem if k[4:] not in drop]
    P=rs(sum(terms)/sum(abs(t).max()>0 for t in terms))
    lpc=0
    for r in ['phi4','q14','mistral','gemma']:
        p='bicl__bicl_'+r; zz=z[p+'__plain']+twin*np.where(z[p+'__multi'][:,None],z[p+'__cent'],0)
        lpc=lpc+0.25*ls(zz)
    return (1-share)*np.log(np.maximum(P,1e-15))+share*lpc
def sk(L,s=0.30,rho=0.35):
    P=rs(L); Q=P.copy(); marg=np.clip(P.mean(0),1e-6,None); marg/=marg.sum()
    prior=np.ones(18)/18  # train prior ~uniform
    t=(1-rho)*marg+rho*prior; t/=t.sum()
    for _ in range(100):
        Q*=(len(Q)*t[None])/Q.sum(0,keepdims=True); Q/=Q.sum(1,keepdims=True)
    return (1-s)*np.log(P+1e-12)+s*np.log(Q+1e-12)
def ba(p,m=None):
    m=np.ones(len(y),bool) if m is None else m
    return np.mean([(p[m&(y==c)]==c).mean() for c in np.unique(y[m])])
ref=LAB[fl['logits'].argmax(1)]
full=LAB[sk(base()).argmax(1)]
print('members',mem,' agreement of reconstruction with saved base logits argmax: %.3f'%(full==ref).mean())
print('saved base BA %.4f | reconstructed %.4f'%(ba(ref),ba(full)))
grp={c:np.where(y==c)[0] for c in np.unique(y)}; rng=np.random.default_rng(0)
B=[{c:g[rng.integers(0,len(g),len(g))] for c,g in grp.items()} for _ in range(1000)]
for drop in [('r27',),('deb',),('r27','deb'),('svc4',),('tfidf',),('distort',)]:
    p=LAB[sk(base(drop)).argmax(1)]
    a1,a0=p==y,full==y; o=[np.mean([a1[ix].mean()-a0[ix].mean() for ix in b.values()]) for b in B]
    print(f"drop {'+'.join(drop):10s} BA {ba(p):.4f} ({ba(p)-ba(full):+.4f}) [90% {np.percentile(o,5):+.4f},{np.percentile(o,95):+.4f}]  kir {ba(p,S=='kirderf')-ba(full,S=='kirderf'):+.4f} col {ba(p,S=='coltondowning')-ba(full,S=='coltondowning'):+.4f}  changed {(p!=full).sum()}")
