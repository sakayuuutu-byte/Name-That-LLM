"""exp49: a Gemini Flash trio specialist (3.6/3.7/3.8) on top of the tbn12321 stack OOF (prompt-grouped 5 folds).

For fold k a 3-class char TF-IDF LR is fit on: arm P Open Pool trio rows (no train prompts), arm PO pool + our stage-1
passages whose prompt is not in fold k, arm PT pool + train rows of the other folds, arm POT all three. Inside the trio
the stack's log-probs move toward the specialist with weight beta (the trio's total mass stays):
  lp[trio] = log( mass * softmax(lp[trio] + beta * spec_logp) ).  beta picked on 4 folds, scored on the 5th.
    python cv/exp49_gemini_trio_on_tbn.py stack_oof.npz POOL.parquet stage1/out/gbulk.csv
"""
import sys, os, warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax, logsumexp
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
tr = pd.read_csv(os.path.join(HERE, "..", "train.csv"))
z = np.load(sys.argv[1], allow_pickle=False); labels = list(z["labels"]); assert list(z["ids"]) == tr.id.tolist()
y = z["y"]; fold = z["folds"]; T = log_softmax(z["lp"].astype(np.float64), 1)
TRIO = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]; ti = [labels.index(l) for l in TRIO]
q = pd.read_parquet(sys.argv[2], columns=["text", "model", "gen_route", "max_sim_train_prompt", "flag_near_train_prompt",
                                           "flag_train_prompt_regen", "flag_kb_proxy", "flag_kb_proxy_after_ruling"])
for f in ["flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy", "flag_kb_proxy_after_ruling"]:
    q = q[~q[f].fillna(False).astype(bool)]
q = q[q.model.isin(TRIO) & q.text.notna() & ~q.gen_route.fillna("").str.lower().str.contains("kaggle|proxy")
      & (q.max_sim_train_prompt.fillna(0) < .2) & ~q.text.str.contains("—")]
q = q.groupby("model").sample(n=3000, random_state=0)
new = pd.read_csv(sys.argv[3]); new = new[(new.finish == "stop") & ~new.text.str.contains("—")]; new["pid"] = new.prompt_id.str[1:]


def BA(p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


base = T.argmax(1)
gm = np.isin(y, ti)
print(f"stack BA {BA(base):.4f}; Gemini trio confusion (rows = truth, cols = predicted trio / other):")
for c in ti:
    r = base[y == c]
    print(f"  {labels[c]:18s}", [int(np.sum(r == d)) for d in ti], "other", int(np.sum(~np.isin(r, ti))))
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
v.fit(pd.concat([q.text, new.text, tr.text[gm]]))
Fq, Fn, Ft = v.transform(q.text), v.transform(new.text), v.transform(tr.text)
yq, yn = q.model.map(TRIO.index).values, new.model.map(TRIO.index).values
yt = np.array([TRIO.index(m) if m in TRIO else -1 for m in tr.model])


def spec(arm):
    S = np.zeros((len(tr), 3))
    for k in range(5):
        te = fold == k; held = set(tr.prompt_id[te])
        X, Y = [Fq], [yq]
        if "O" in arm:
            m = ~new.pid.isin(held).values; X.append(Fn[m]); Y.append(yn[m])
        if "T" in arm:
            m = (~te) & (yt >= 0); X.append(Ft[m]); Y.append(yt[m])
        clf = LogisticRegression(C=4, max_iter=3000).fit(vstack(X), np.concatenate(Y))
        S[te] = clf.predict_log_proba(Ft[te])
    return S


def apply(S, beta):
    out = T.copy(); sub = T[:, ti]; mass = logsumexp(sub, 1, keepdims=True)
    out[:, ti] = mass + log_softmax(sub + beta * S, 1)
    return out


BETAS = np.round(np.arange(0, 2.01, 0.1), 2)
for arm in ["P", "PO", "PT", "POT"]:
    S = spec(arm)
    from sklearn.metrics import roc_auc_score
    m78 = np.isin(y, ti[1:])
    auc = roc_auc_score(y[m78] == ti[1], S[m78, 1] - S[m78, 2])
    pred = np.zeros(len(tr), int); chosen = []
    for k in range(5):
        tn = fold != k
        def ba_on(mask, b):
            p = apply(S, b).argmax(1)
            return np.mean([np.mean(p[mask & (y == c)] == c) for c in np.unique(y[mask])])
        b = max(BETAS, key=lambda b: ba_on(tn, b)); chosen.append(b)
        pred[fold == k] = apply(S, b).argmax(1)[fold == k]
    trio_rec = [np.mean(pred[y == c] == c) for c in ti]
    print(f"arm {arm:3s}: spec 3.7-vs-3.8 AUC {auc:.3f} | nested BA {BA(pred):.4f} ({BA(pred) - BA(base):+.4f}) betas {chosen} "
          f"| trio recall {np.round(trio_rec, 3)} (stack {np.round([np.mean(base[y == c] == c) for c in ti], 3)})")
