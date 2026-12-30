"""お題をまたいだ著者の重心でテスト内を反復補正する試算(ラベル不使用・トランスダクティブ)。
5分割: 各foldの約30お題(540行)を『テスト』とみなし、土台=Qwen OOFから開始。"""
import numpy as np, pandas as pd, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax
warnings.filterwarnings('ignore')
S='/tmp/claude-0/s/023398823123/scratchpad'
tr=pd.read_csv('/home/user/Name-That-LLM/train.csv')
z=np.load(f'{S}/oof/siddhantrajhans__name-that-llm-pipeline-code/oof__q38r4__oof.npz')
ix={k:i for i,k in enumerate(z['ids'].tolist())}; L=list(z['labels'])
base=log_softmax(z['lp'][[ix[i] for i in tr.id]],1); y=np.array([L.index(m) for m in tr.model]); g=tr.prompt_id.to_numpy()
ba=lambda p,m: np.mean([(p[m][y[m]==k]==k).mean() for k in range(18)])
def assign(P,rows):
    q=np.full(len(y),-1)
    for pid in np.unique(g[rows]):
        idx=np.flatnonzero(g==pid); r,c=linear_sum_assignment(-P[idx]); q[idx[r]]=c
    return q
views={'char':TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=200000),
       'word':TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)}
for vn,vec in views.items():
    X=normalize(vec.fit_transform(tr.text))
    for w in (2.0,5.0,10.0):
        res={0:[],1:[],3:[]}; m=np.zeros(len(y),bool)
        for _,te in GroupKFold(5).split(X,y,g):
            P=base.copy(); a=assign(P,te); res[0].append((te,a.copy()))
            for it in range(1,4):
                Xt=X[te]; Pt=np.exp(P[te]-P[te].max(1,keepdims=True)); Pt/=Pt.sum(1,keepdims=True)
                C=(Pt.T@Xt); C=normalize(np.asarray(C))             # 柔らかい割当で各クラスの重心
                sim=np.asarray(Xt@C.T)                               # 自己寄与は小さいが残る
                sim=(sim-sim.mean(1,keepdims=True))/ (sim.std(1,keepdims=True)+1e-9)
                P=base.copy(); P[te]=base[te]+w*0.1*sim
                if it in res: res[it].append((te,assign(P,te)))
        out=[]
        for it,lst in res.items():
            q=np.full(len(y),-1)
            for te,a in lst: q[te]=a[te]
            out.append(f"反復{it}: {np.mean([(q[y==k]==k).mean() for k in range(18)]):.4f}")
        print(vn,f"w={w}",' | '.join(out))
