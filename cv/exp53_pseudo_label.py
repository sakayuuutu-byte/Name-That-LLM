"""exp53: self-training (pseudo labels) on the 1,753 labelled fresh passages, on top of the 0.796 writer stage.

Start = our 0.780 final + the writer stage with public settings (exp51, BA 0.7293).
Pseudo model = char_wb 2-5 TF-IDF + logistic regression, trained on train.csv + the fresh rows whose pipeline
confidence >= t, labelled with the pipeline's own answer (no true fresh label is used for training).
Only rows below t are changed: score = log P_pipe + w * log P_tfidf.
Control = the same TF-IDF model trained on train.csv alone, blended the same way: the pseudo-label effect is the
difference between the two, not the effect of adding a TF-IDF member.
(t, w) picked on 4 prompt-grouped folds, scored on the 5th.

    python cv/exp53_pseudo_label.py META.npz OUT_DIR
"""
import glob
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

exec(open("cv/exp51_writer_fresh.py").read().split("pub = decide")[0])  # data, decide(), ba(), boot(), lsm()

SHARE, TAU, HOLD, CARE, SURE, TOP = 0.6, 0.5, 1.0, 1.0, 0.97, 6
z = L.copy()
m = np.flatnonzero(z.argmax(1) != y_cur)
z[m, y_cur[m]] = z[m].max(1) + HOLD
z = lsm(z)
score = z.copy()
for i in range(n):
    if not read[i] or np.exp(z[i].max()) >= SURE:
        continue
    c = np.array(sorted(set(np.argsort(-z[i], kind="stable")[:TOP].tolist()) | {int(y_cur[i])}))
    c = c[np.isfinite(S[i, c])]
    if len(c) < 2:
        continue
    a = lsm(TAU * S[i, c])
    v = (1 - SHARE) * z[i, c] + SHARE * a - CARE * ((c != y_cur[i]) & (own[c] | own[y_cur[i]]))
    row = np.full(18, -1e9)
    row[c] = v
    score[i] = lsm(row[None])[0]
pipe = score.argmax(1)
pub = decide(SHARE, TAU, HOLD, CARE, SURE, TOP)
agree = (pipe == pub).mean()
# the writer's v mixes a small CARE penalty into the argmax only; pipe should equal pub
print(f"pipeline answers reproduce exp51: {agree:.4f}   BA {ba(pipe):.4f}")
conf = np.exp(score.max(1))
print("confidence quantiles", np.round(np.quantile(conf, [0.1, 0.25, 0.5, 0.75, 0.9]), 3))

tr = pd.read_csv("train.csv")
texts = pd.read_csv(sys.argv[1].replace("meta.npz", "ds/plan.json"), nrows=0) if False else None
import json
plan = json.load(open(sys.argv[1].replace("meta.npz", "ds/plan.json")))
ftext = [""] * n
for r in plan["rows"]:
    ftext[r["i"]] = r["t"]
ytr = pd.Index(tags).get_indexer(tr.model)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=300000, sublinear_tf=True)
vec.fit(list(tr.text.fillna("")) + ftext)  # vocabulary from train + test text (unlabelled): allowed at test time
Xtr, Xf = vec.transform(tr.text.fillna("")), vec.transform(ftext)


def fit_predict(extra):
    from scipy.sparse import vstack
    X = vstack([Xtr, Xf[extra]]) if len(extra) else Xtr
    y = np.concatenate([ytr, pipe[extra]]) if len(extra) else ytr
    clf = LogisticRegression(C=4, max_iter=2000)
    clf.fit(X, y)
    lp = np.full((n, 18), -30.0)
    lp[:, clf.classes_] = clf.predict_log_proba(Xf)
    return lsm(lp)


T = [0.6, 0.8, 0.9, 0.95]
W = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
lp_ctrl = fit_predict(np.array([], int))
lp_ps = {t: fit_predict(np.flatnonzero(conf >= t)) for t in T}
for t in T:
    k = conf >= t
    print(f"t {t}: {k.sum()} pseudo rows, pseudo-label accuracy {(pipe[k] == yt[k]).mean():.3f}")
print(f"TF-IDF alone on fresh: train-only {ba(lp_ctrl.argmax(1)):.4f}   "
      + "  ".join(f"t{t} {ba(lp_ps[t].argmax(1)):.4f}" for t in T))


def apply(lp, t, w):
    p = pipe.copy()
    low = conf < t
    p[low] = (score[low] + w * lp[low]).argmax(1)
    return p


cand = {("ctrl", t, w): apply(lp_ctrl, t, w) for t in T for w in W}
cand.update({("pseudo", t, w): apply(lp_ps[t], t, w) for t in T for w in W})
cand[("none", 0, 0)] = pipe
print("\nall rows (optimistic), best per kind:")
for kind in ["ctrl", "pseudo"]:
    g = max((k for k in cand if k[0] == kind), key=lambda k: ba(cand[k]))
    print(f"  {kind:6s} {g}: {ba(cand[g]):.4f}  (start {ba(pipe):.4f})")
ug = np.unique(groups)
fold_of = dict(zip(ug, np.random.default_rng(1).permutation(len(ug)) % 5))
fold = np.array([fold_of[g] for g in groups])
for kind in ["ctrl", "pseudo"]:
    keys = [k for k in cand if k[0] in (kind, "none")]
    nest = pipe.copy()
    for f in range(5):
        trm = fold != f
        g = max(keys, key=lambda k: ba(cand[k], trm))
        print(f"  {kind} fold {f}: picked {g}")
        nest[~trm] = cand[g][~trm]
    lo, hi = boot(nest, pipe)
    print(f"nested {kind}: {ba(nest):.4f} vs start {ba(pipe):.4f}: {ba(nest) - ba(pipe):+.4f} [{lo:+.4f}, {hi:+.4f}]")
    if kind == "ctrl":
        nest_ctrl = nest
lo, hi = boot(nest, nest_ctrl)
print(f"pseudo vs control (the pseudo-label effect itself): {ba(nest) - ba(nest_ctrl):+.4f} [{lo:+.4f}, {hi:+.4f}]")
print("\nfixed settings, gain over start [90%]:")
for t in [0.8, 0.9]:
    for w in [0.2, 0.5]:
        for kind in ["ctrl", "pseudo"]:
            p = cand[(kind, t, w)]
            lo, hi = boot(p, pipe)
            print(f"  {kind:6s} t {t} w {w}: {ba(p) - ba(pipe):+.4f} [{lo:+.4f}, {hi:+.4f}]  changed {(p != pipe).sum()}")
