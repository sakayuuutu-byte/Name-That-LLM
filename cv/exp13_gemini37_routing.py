"""exp13: is the host's own gemini-3.7-flash label partly 3.8 (API routing)?

Tool: char+word TF-IDF logistic regression, 3.7 vs 3.8, trained on Open Pool rows with a documented Vertex AI
route (c0nn1e matched pairs: same prompt answered by both). Vertex still served the real 3.7 after AI Studio
started routing 3.7 requests to 3.8 (Oct 8), so these labels are trustworthy.

Checks:
  held-out  : other Vertex sources (davidpiln, alperen, lxdlxdlxd) -> how well the tool separates clean 3.7/3.8
  positive  : gemini37_unverified.parquet (AI Studio / undocumented route) -> should look like 3.8 if routed
  host      : train.csv gemini-3.6 / 3.7 / 3.8 -> where does the host's 3.7 sit?
Paired version: score(3.7) - score(3.8) on the same prompt, which removes topic.

usage: python cv/exp13_gemini37_routing.py POOL_DIR TRAIN_CSV
"""
import sys
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

pool_dir, train_csv = sys.argv[1], sys.argv[2]
P = pd.read_parquet(f"{pool_dir}/pool.parquet", columns=["text", "model", "source_dataset", "gen_route", "prompt_group"])
U = pd.read_parquet(f"{pool_dir}/gemini37_unverified.parquet.dl", columns=["text", "model", "source_dataset", "prompt_group"])
T = pd.read_csv(train_csv)
G37, G38, G36 = "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.6-flash"

fit = P[(P.source_dataset == "c0nn1e/ntl-gemini-37-38-flash-matched-pairs") & P.model.isin([G37, G38])]
held_src = ["davidpiln/ntl-vertex-gemini-gen", "alperen5252525/ntl-vertex-gemini-proxy-gpt-generations",
            "lxdlxdlxd/ntl-synth-generations-v1"]
held = P[P.source_dataset.isin(held_src) & P.model.isin([G37, G38])]

v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=300000)
v2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
X = hstack([v1.fit_transform(fit.text), v2.fit_transform(fit.text)]).tocsr()
y = (fit.model == G38).values.astype(int)
clf = LogisticRegression(C=2.0, max_iter=3000).fit(X, y)
score = lambda s: clf.decision_function(hstack([v1.transform(s), v2.transform(s)]).tocsr())  # high = 3.8-like

# in-sample cross-check with a prompt split (so the reported tool quality is honest)
pg = fit.prompt_group.astype(str).values
rng = np.random.default_rng(0)
ug = np.unique(pg); te = np.isin(pg, rng.choice(ug, len(ug) // 5, replace=False))
c2 = LogisticRegression(C=2.0, max_iter=3000).fit(X[~te], y[~te])
print(f"tool, prompt-split on c0nn1e: AUC {roc_auc_score(y[te], c2.decision_function(X[te])):.3f}")

def summary(name, s):
    print(f"  {name:<34} n={len(s):5d}  mean {np.mean(s):+.3f}  median {np.median(s):+.3f}  share>0 {np.mean(s > 0):.2f}")

print("\nscore (high = 3.8-like), threshold 0")
for src in held_src:
    h = held[held.source_dataset == src]
    for m in (G37, G38):
        summary(f"{src.split('/')[0]} {m[7:10]}", score(h[h.model == m].text))
    hy = (h.model == G38).values
    print(f"    AUC {roc_auc_score(hy, score(h.text)):.3f}")
summary("UNVERIFIED 3.7 (AI Studio etc.)", score(U.text))
for src, n in U.source_dataset.value_counts().head(5).items():
    summary(f"   {src[:30]}", score(U[U.source_dataset == src].text))
s36, s37, s38 = (score(T[T.model == m].text) for m in (G36, G37, G38))
summary("HOST 3.6", s36); summary("HOST 3.7", s37); summary("HOST 3.8", s38)
print(f"  host AUC 3.7 vs 3.8: {roc_auc_score(np.r_[np.zeros(len(s37)), np.ones(len(s38))], np.r_[s37, s38]):.3f}"
      f"   3.6 vs 3.8: {roc_auc_score(np.r_[np.zeros(len(s36)), np.ones(len(s38))], np.r_[s36, s38]):.3f}")

# paired: same prompt, 3.7 minus 3.8
def paired(df, mcol="model", gcol="prompt_group"):
    d = df[df[mcol].isin([G37, G38])].copy(); d["s"] = score(d.text)
    w = d.pivot_table(index=gcol, columns=mcol, values="s", aggfunc="first").dropna()
    return (w[G37] - w[G38]).values

print("\npaired score(3.7) - score(3.8) on the same prompt (negative = 3.7 looks less 3.8-like, as it should)")
for src in held_src:
    dd = paired(held[held.source_dataset == src])
    if len(dd): print(f"  {src.split('/')[0]:<14} n={len(dd):4d} mean {dd.mean():+.3f}  share<0 {np.mean(dd < 0):.2f}")
dh = paired(T, gcol="prompt_id")
print(f"  {'HOST train':<14} n={len(dh):4d} mean {dh.mean():+.3f}  share<0 {np.mean(dh < 0):.2f}")
# unverified 3.7 paired with a 3.8 answer to the same prompt from the main pool (any source)
p38 = P[P.model == G38][["prompt_group", "text"]].copy(); p38["s"] = score(p38.text)
m38 = p38.groupby("prompt_group").s.mean()
u = U.copy(); u["s"] = score(u.text); u = u[u.prompt_group.isin(m38.index)]
du = (u.s - m38.loc[u.prompt_group].values).values
print(f"  {'UNVERIFIED':<14} n={len(du):4d} mean {du.mean():+.3f}  share<0 {np.mean(du < 0):.2f}  (vs pool 3.8 mean of that prompt)")
np.save("/tmp/exp13_host_paired.npy", dh)

# relative position of 3.7 between 3.8 (0) and 3.6 (1), same source -> removes domain scale
print("\nposition of 3.7 on the 3.8 -> 3.6 axis (0 = like 3.8, 1 = like 3.6)")
for name, df in [("alperen (Vertex)", P[P.source_dataset == "alperen5252525/ntl-vertex-gemini-proxy-gpt-generations"]),
                 ("lxdlxdlxd (Vertex)", P[P.source_dataset == "lxdlxdlxd/ntl-synth-generations-v1"]),
                 ("HOST train", T)]:
    m = {k: score(df[df.model == k].text).mean() for k in (G36, G37, G38)}
    print(f"  {name:<20} 3.6 {m[G36]:+.3f}  3.7 {m[G37]:+.3f}  3.8 {m[G38]:+.3f}  position {(m[G37]-m[G38])/(m[G36]-m[G38]):.2f}")
