"""exp47: does the stage-1 Gemini data (host-like recipe, train prompts) help tell the host's Gemini Flash trio apart?

Free check with a char+word TF-IDF logistic regression before any GPU run. Test = the host's train rows of
gemini-3.6/3.7/3.8-flash (450). The new passages answer train prompts, so prompts are split in 2 halves: the host rows
of half k are predicted by a model that saw no new passage from half k (Open Pool rows never use train prompts).
Arms: pool only / new only / pool + new (new rows weighted w). Metrics: trio BA and the 3.7-vs-3.8 AUC on host rows.
    python cv/exp47_gemini_trio_tfidf.py POOL.parquet train.csv stage1/out/gbulk.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

L = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
POOL, TRAIN, NEW = sys.argv[1:4]
cols = ["text", "model", "gen_route", "max_cos_train", "max_sim_train_prompt", "flag_near_train_prompt",
        "flag_train_prompt_regen", "flag_kb_proxy_after_ruling", "flag_kb_proxy", "flag_gemini37_routing_risk"]
p = pd.read_parquet(POOL, columns=cols)
p = p[p.model.isin(L) & p.text.notna()]
for f in cols[5:]:
    p = p[~p[f].fillna(False).astype(bool)]
r = p.gen_route.fillna("").str.lower()
p = p[~r.str.contains("kaggle|proxy") & (p.max_sim_train_prompt.fillna(0) < 0.20) & (p.max_cos_train.fillna(0) < 0.90)]
p = p[~p.text.str.contains("—") & p.text.str.split().str.len().between(30, 320)].drop_duplicates("text")
p = p.groupby("model").sample(n=3000, random_state=0, replace=False) if p.model.value_counts().min() >= 3000 else p
tr = pd.read_csv(TRAIN); host = tr[tr.model.isin(L)].reset_index(drop=True)
new = pd.read_csv(NEW); new = new[(new.finish == "stop") & ~new.text.astype(str).str.contains("—")]
new = new[new.text.str.split().str.len().between(30, 320)]
new["pid"] = new.prompt_id.str[1:]
print("pool", p.model.value_counts().to_dict(), "| new", new.model.value_counts().to_dict(), "| host", len(host))
pids = np.sort(host.prompt_id.astype(str).unique()) if "prompt_id" in host else None
rng = np.random.default_rng(0); half = {q: i % 2 for i, q in enumerate(rng.permutation(pids))}
hh = host.prompt_id.astype(str).map(half).values
nh = new.pid.map(lambda q: half.get(q, half.get("p" + q, -1))).values
if (nh == -1).all():
    nh = new.prompt_id.map(lambda q: half.get(q[1:], -1)).values
print("new rows with a known prompt half:", (nh >= 0).mean().round(3))
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
cv_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
alltext = pd.concat([p.text, new.text, host.text])
wv.fit(alltext); cv_.fit(alltext)
X = lambda t: hstack([wv.transform(t), cv_.transform(t)]).tocsr()
Xp, Xn, Xh = X(p.text), X(new.text), X(host.text)
yp, yn, yh = p.model.map(L.index).values, new.model.map(L.index).values, host.model.map(L.index).values


def run(use_pool, use_new, w=1.0):
    lp = np.zeros((len(host), 3))
    for k in (0, 1):
        parts, ys, ws = [], [], []
        if use_pool:
            parts.append(Xp); ys.append(yp); ws.append(np.ones(len(yp)))
        if use_new:
            m = nh != k
            parts.append(Xn[m]); ys.append(yn[m]); ws.append(np.full(m.sum(), w))
        from scipy.sparse import vstack
        clf = LogisticRegression(C=4, max_iter=3000, class_weight="balanced")
        clf.fit(vstack(parts), np.concatenate(ys), sample_weight=np.concatenate(ws))
        lp[hh == k] = clf.predict_log_proba(Xh[hh == k])
    m = yh > 0
    auc = roc_auc_score(yh[m] == 1, lp[m, 1] - lp[m, 2])
    return balanced_accuracy_score(yh, lp.argmax(1)), auc


for name, args in [("pool only", (1, 0)), ("new only", (0, 1)), ("pool + new", (1, 1)), ("pool + new x3", (1, 1, 3.0))]:
    b, a = run(*args)
    print(f"{name:15s} trio BA {b:.3f}   3.7-vs-3.8 AUC {a:.3f}")
