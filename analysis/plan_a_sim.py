"""案Aの試算: GLMで読んだ4割の判定を仮ラベルにして安い判定器を学習し、読まなかった6割に当てる。
土台=Qwen3.8-27B OOF、教師=Qwen+GLM-5.3/Flash尤度特徴の18クラス頭(お題GroupKFoldのOOF)。正解は評価にだけ使う。"""
import numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax
warnings.filterwarnings('ignore')
S='/tmp/claude-0/s/023398823123/scratchpad'
tr=pd.read_csv('/home/user/Name-That-LLM/train.csv')
z=np.load(f'{S}/oof/siddhantrajhans__name-that-llm-pipeline-code/oof__q38r4__oof.npz')
ix={k:i for i,k in enumerate(z['ids'].tolist())}; L=list(z['labels'])
base=log_softmax(z['lp'][[ix[i] for i in tr.id]],1); y=np.array([L.index(m) for m in tr.model]); g=tr.prompt_id.to_numpy()
G53,GF=L.index('glm-5.3'),L.index('glm-5.3-flash'); N=len(y)
feat=pd.read_csv(f'{S}/dl/glmtr/features_256.csv').set_index('id').loc[tr.id]
X=np.hstack([base,feat.to_numpy(float)])
ba=lambda p: np.mean([(p[y==k]==k).mean() for k in range(18)])
def assign(P):
    q=P.argmax(1).copy()
    for idx in tr.groupby('prompt_id').indices.values():
        r,c=linear_sum_assignment(-P[idx]); q[idx[r]]=c
    return q
# 教師: GLM尤度を読んだ場合の18クラス事後(OOF)
teach=np.zeros((N,18))
for a,b in GroupKFold(5).split(X,y,g):
    sc=StandardScaler().fit(X[a]); m=LogisticRegression(C=0.3,max_iter=3000).fit(sc.transform(X[a]),y[a]); teach[b]=m.predict_log_proba(sc.transform(X[b]))
three=lambda P: np.where(P.argmax(1)==G53,0,np.where(P.argmax(1)==GF,1,2))
yt3=np.where(y==G53,0,np.where(y==GF,1,2))
pb=np.exp(base); score=pb[:,G53]+pb[:,GF]
def run(frac, w_list=(0.5,1.0,2.0)):
    k=int(round(frac*N)); read=np.zeros(N,bool); read[np.argsort(-score)[:k]]=True
    isg=(y==G53)|(y==GF)
    print(f"\n=== 読む割合 {frac:.0%} ({k}行) ===")
    print(f"正解GLM行 {isg.sum()} のうち読む側に入る: {(isg&read).sum()} ({(isg&read).sum()/isg.sum():.1%}) / 読まれない側: {(isg&~read).sum()}")
    lost=y[isg&~read]; pl=base[isg&~read].argmax(1)
    print("  読まれないGLM行の土台判定:",pd.Series([L[i] for i in pl]).value_counts().head(6).to_dict(), "| 正解数", int((pl==lost).sum()))
    cur=base.copy(); cur[read]=teach[read]
    full=teach
    print(f"BA top1: 土台のみ {ba(base.argmax(1)):.4f} | 現行(読む行だけ教師) {ba(cur.argmax(1)):.4f} | 全行読む {ba(full.argmax(1)):.4f}")
    print(f"BA 割当: 土台のみ {ba(assign(base)):.4f} | 現行 {ba(assign(cur)):.4f} | 全行読む {ba(assign(full)):.4f}")
    # 生徒: 読んだ行の教師3値を仮ラベル -> 文字TF-IDF+LR -> 読まない行
    pl3=three(teach[read]); print("  仮ラベル内訳(GLM53/Flash/他):",np.bincount(pl3,minlength=3).tolist(),
        "| 仮ラベル正解率", f"{(pl3==yt3[read]).mean():.3f}", "| GLM系に限る正解率", f"{(pl3==yt3[read])[pl3<2].mean():.3f}")
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=200000)
    Xt=vec.fit_transform(tr.text); stu=LogisticRegression(C=2.0,max_iter=3000,class_weight='balanced').fit(Xt[read],pl3)
    ps=stu.predict_log_proba(Xt[~read])  # 列: 0=GLM53,1=Flash,2=他
    pr=ps.argmax(1); t3=yt3[~read]
    print(f"  生徒の読まない側での成績: GLM行の再現率 {(pr[t3<2]<2).mean():.3f} / 5.3-Flash区別 {(pr[t3<2]==t3[t3<2]).mean():.3f} / 誤ってGLM判定 {(pr[t3==2]<2).mean():.3f}")
    for w in w_list:
        P=cur.copy(); adj=P[~read]
        adj[:,G53]+=w*(ps[:,0]-ps[:,2]); adj[:,GF]+=w*(ps[:,1]-ps[:,2]); P[~read]=adj
        print(f"  案A w={w}: BA top1 {ba(P.argmax(1)):.4f} (差 {ba(P.argmax(1))-ba(cur.argmax(1)):+.4f}) | 割当 {ba(assign(P)):.4f} (差 {ba(assign(P))-ba(assign(cur)):+.4f})")
    # 代替: 生徒で「次に読む行」を選ぶ (追加で5%読む予算)
    extra=int(0.05*N); un=np.flatnonzero(~read)
    for name,s in [('土台順',score[un]),('生徒順',np.exp(ps[:,0])+np.exp(ps[:,1]))]:
        pick=un[np.argsort(-s)[:extra]]; P=cur.copy(); P[pick]=teach[pick]
        print(f"  +5%追加読み({name}): 正解GLM行を拾った数 {((y[pick]==G53)|(y[pick]==GF)).sum()} | BA割当 {ba(assign(P)):.4f}")
for f in (0.4,0.25): run(f)
