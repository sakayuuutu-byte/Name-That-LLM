"""exp48: our stage-1 Gemini passages -> host rows, pairwise, prompt-held-out (2 halves of the 150 train prompts).
char TF-IDF LR trained only on our passages from the other half; compared with Open Pool-trained (no train prompts)
and host-CV (GroupKFold by prompt) references.  python cv/exp48_gemini_pairs_split.py POOL.parquet train.csv gbulk.csv
"""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
POOL, TRAIN, NEW = sys.argv[1:4]
tr = pd.read_csv(TRAIN); new = pd.read_csv(NEW); new = new[(new.finish == "stop") & ~new.text.str.contains("—")]
new["pid"] = new.prompt_id.str[1:]
q = pd.read_parquet(POOL, columns=["text", "model", "gen_route", "max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt",
                                    "flag_train_prompt_regen", "flag_kb_proxy", "flag_kb_proxy_after_ruling"])
for f in ["flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy", "flag_kb_proxy_after_ruling"]:
    q = q[~q[f].fillna(False).astype(bool)]
q = q[~q.gen_route.fillna("").str.lower().str.contains("kaggle|proxy") & (q.max_sim_train_prompt.fillna(0) < .2)
      & ~q.text.str.contains("—") & q.text.notna()]
rng = np.random.default_rng(0); pids = rng.permutation(np.sort(tr.prompt_id.unique()))
half = {p: i % 2 for i, p in enumerate(pids)}
for A, B in [("gemini-3.6-flash", "gemini-3.8-flash"), ("gemini-3.6-flash", "gemini-3.7-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]:
    h = tr[tr.model.isin([A, B])].reset_index(drop=True); n = new[new.model.isin([A, B])]; pl = q[q.model.isin([A, B])]
    pl = pl.groupby("model").sample(n=min(3000, pl.model.value_counts().min()), random_state=0)
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
    v.fit(pd.concat([h.text, n.text, pl.text]))
    Fh, Fn, Fp = v.transform(h.text), v.transform(n.text), v.transform(pl.text)
    yh, yn, yp = (h.model == A).values, (n.model == A).values, (pl.model == A).values
    hh, nh = h.prompt_id.map(half).values, n.pid.map(half).values
    cv = cross_val_predict(LogisticRegression(C=4, max_iter=3000), Fh, yh, groups=h.prompt_id, cv=GroupKFold(5), method="predict_proba")[:, 1]
    po = LogisticRegression(C=4, max_iter=3000).fit(Fp, yp).predict_proba(Fh)[:, 1]
    ours, both = np.zeros(len(h)), np.zeros(len(h))
    from scipy.sparse import vstack
    for k in (0, 1):
        m = nh != k
        ours[hh == k] = LogisticRegression(C=4, max_iter=3000).fit(Fn[m], yn[m]).predict_proba(Fh[hh == k])[:, 1]
        both[hh == k] = LogisticRegression(C=4, max_iter=3000).fit(vstack([Fp, Fn[m]]), np.r_[yp, yn[m]]).predict_proba(Fh[hh == k])[:, 1]
    # also: ours trained on the SAME prompts (replay, leaks per-prompt content; not available at test time)
    same = LogisticRegression(C=4, max_iter=3000).fit(Fn, yn).predict_proba(Fh)[:, 1]
    print(f"{A[7:10]} vs {B[7:10]}: host-CV {roc_auc_score(yh, cv):.3f} | pool {roc_auc_score(yh, po):.3f} | "
          f"ours(other prompts, n={int((nh != 0).sum())}) {roc_auc_score(yh, ours):.3f} | pool+ours {roc_auc_score(yh, both):.3f} | "
          f"ours same prompts (leaky) {roc_auc_score(yh, same):.3f}")
