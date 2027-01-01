"""exp55: learn the writer stage's final decision (stacking / learning to rank) instead of the hand rule.

The 0.796 rule: v = 0.4 * pipeline score + 0.6 * writer score (tau 0.5), minus 1.0 when a GLM/Kimi answer would change.
Here a LightGBM model scores each (row, candidate author) pair from features of both stages and picks the best candidate.
Rows and candidates as in the public rule (pipeline not yet sure, top-6 + present answer); classic stacking features:
pipeline score / rank / gap, writer score / rank / gap (also per token), present-answer flag, earlier-stage move flag,
candidate class and family, same family as the pipeline's top, GLM/Kimi flags, row margins, number of mates.
Class-balanced weights (the metric is balanced accuracy). Nested prompt-grouped 5 folds; compared with the public rule.

    python cv/exp55_writer_stacker.py META.npz OUT_DIR
"""
import glob
import json
import sys
import warnings

import lightgbm as lgb
import numpy as np

warnings.filterwarnings("ignore")
exec(open("cv/exp51_writer_fresh.py").read().split("pub = decide")[0])  # data, decide(), ba(), boot(), lsm()
NT = np.zeros(n)
for f in sorted(glob.glob(f"{sys.argv[2]}/out_?.npz")):
    o = np.load(f)
    NT[o["rows"]] = o["n"]
plan = json.load(open(sys.argv[1].replace("meta.npz", "ds/plan.json")))
mates = np.zeros(n)
for r in plan["rows"]:
    mates[r["i"]] = len(r["m"])
fam = np.array([t.split("-")[0].replace("claude", "c").replace("gemini", "g")[:4] for t in tags])
fam_id = {f: k for k, f in enumerate(sorted(set(fam)))}
famn = np.array([fam_id[f] for f in fam])

pub = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
z = L.copy()
mv = z.argmax(1) != y_cur
m = np.flatnonzero(mv)
z[m, y_cur[m]] = z[m].max(1) + 1.0
z = lsm(z)
elig = read & (np.exp(z.max(1)) < 0.97)
X, Y, R, C = [], [], [], []
for i in np.flatnonzero(elig):
    c = np.array(sorted(set(np.argsort(-z[i], kind="stable")[:6].tolist()) | {int(y_cur[i])}))
    c = c[np.isfinite(S[i, c])]
    if len(c) < 2:
        continue
    zc, sc = z[i, c], S[i, c]
    w = lsm(sc[None])[0]
    zr, wr = (-zc).argsort().argsort(), (-sc).argsort().argsort()
    top = c[zc.argmax()]
    zs = np.sort(z[i])
    for k, cc in enumerate(c):
        X.append([zc[k], zr[k], zc.max() - zc[k], w[k], wr[k], sc.max() - sc[k], (sc.max() - sc[k]) / max(NT[i], 1),
                  cc == y_cur[i], mv[i], cc, famn[cc], famn[cc] == famn[top], own[cc], own[y_cur[i]],
                  zs[-1] - zs[-2], np.sort(sc)[-1] - np.sort(sc)[-2], mates[i], len(c), NT[i]])
        Y.append(cc == yt[i]), R.append(i), C.append(cc)
X, Y, R, C = np.array(X, float), np.array(Y, int), np.array(R), np.array(C)
print(f"eligible rows {elig.sum()}, pairs {len(Y)}, rows whose true author is a candidate {len(set(R[Y == 1]))}")
cnt = np.bincount(yt, minlength=18)
wt = 1.0 / cnt[yt[R]]
ug = np.unique(groups)
fold_of = dict(zip(ug, np.random.default_rng(1).permutation(len(ug)) % 5))
fold = np.array([fold_of[g] for g in groups])


def run(params, rounds):
    out = pub.copy()  # rows outside the stage keep the public-rule answer (= pipeline answer there)
    for f in range(5):
        trm, tem = fold[R] != f, fold[R] == f
        mdl = lgb.train(params, lgb.Dataset(X[trm], Y[trm], weight=wt[trm], categorical_feature=[9, 10]), rounds)
        p = mdl.predict(X[tem])
        for i in np.unique(R[tem]):
            k = R[tem] == i
            out[i] = C[tem][k][p[k].argmax()]
    return out


base = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=30, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=0)
print(f"start (0.780 final) {ba(y_cur):.4f}   public writer rule {ba(pub):.4f}")
for nl, rounds in [(3, 200), (7, 200), (7, 400), (15, 300)]:
    st = run(dict(base, num_leaves=nl), rounds)
    lo, hi = boot(st, pub)
    print(f"stacker leaves {nl:2d} rounds {rounds}: {ba(st):.4f}  vs public rule {ba(st) - ba(pub):+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f"  answers differing from public rule {(st != pub).sum()}")
# simpler, harder to overfit: logistic regression on the same features (no class id)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
keep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15]
out = pub.copy()
for f in range(5):
    trm, tem = fold[R] != f, fold[R] == f
    sc_ = StandardScaler().fit(X[trm][:, keep])
    lr = LogisticRegression(C=0.3, max_iter=2000).fit(sc_.transform(X[trm][:, keep]), Y[trm], sample_weight=wt[trm])
    p = lr.decision_function(sc_.transform(X[tem][:, keep]))
    for i in np.unique(R[tem]):
        k = R[tem] == i
        out[i] = C[tem][k][p[k].argmax()]
lo, hi = boot(out, pub)
print(f"logistic stacker: {ba(out):.4f}  vs public rule {ba(out) - ba(pub):+.4f} [{lo:+.4f}, {hi:+.4f}]")
