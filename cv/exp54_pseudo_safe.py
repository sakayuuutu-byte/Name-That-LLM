"""exp54: self-training with the three usual safeguards, on the 1,753 labelled fresh passages (after exp53 failed).

2. agreement: a fresh row is a pseudo label only if the pipeline answer (0.780 final + writer, exp51) agrees with
   the writer alone (argmax of its own scores) ["agree2"], or also with the base readers' argmax ["agree3"], and conf >= t.
3. class balance: at most `cap` pseudo rows per class (most confident first).
5. no double counting: the pseudo model does not add to the pipeline score. For a row below t the pipeline only gives
   its top-k authors; the pseudo model picks among them, and only if it prefers another author by at least `delta`
   (log-prob); otherwise the pipeline answer stays.
Control: the same rule with the TF-IDF model trained on train.csv alone. (t, cap, k, delta, kind) picked on 4
prompt-grouped folds, scored on the 5th.

    python cv/exp54_pseudo_safe.py META.npz OUT_DIR
"""
import itertools
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
src = open("cv/exp53_pseudo_label.py").read()
exec(src.split("T = [0.6")[0])  # pipeline score/pipe/conf, TF-IDF features, fit_predict()

wa = np.where(np.isfinite(S), S, -1e18).argmax(1)  # writer alone (read every row)
rd = L.argmax(1)                                    # base readers
print(f"writer alone BA {ba(wa):.4f}, base readers {ba(rd):.4f}, pipeline {ba(pipe):.4f}")
T, CAP = [0.6, 0.8], [15, 30, 60]
lp = {"ctrl": fit_predict(np.array([], int))}
for kind, t, cap in itertools.product(["agree2", "agree3"], T, CAP):
    ok = (conf >= t) & (pipe == wa) & ((pipe == rd) if kind == "agree3" else True)
    pick = []
    for c in range(18):
        ix = np.flatnonzero(ok & (pipe == c))
        pick += ix[np.argsort(-conf[ix])][:cap].tolist()
    pick = np.array(sorted(pick), int)
    lp[(kind, t, cap)] = fit_predict(pick)
    print(f"{kind} t {t} cap {cap}: {len(pick)} rows, {len(set(pipe[pick]))} classes, accuracy {(pipe[pick] == yt[pick]).mean():.3f}")


def apply(l, t, k, delta):
    p = pipe.copy()
    for i in np.flatnonzero(conf < t):
        c = np.argsort(-score[i])[:k]
        j = c[l[i, c].argmax()]
        if j != pipe[i] and l[i, j] - l[i, pipe[i]] >= delta:
            p[i] = j
    return p


cand = {("none",): pipe}
for t, k, d in itertools.product(T, [2, 3], [0.0, 0.5, 1.0, 2.0]):
    cand[("ctrl", t, k, d)] = apply(lp["ctrl"], t, k, d)
    for kind, cap in itertools.product(["agree2", "agree3"], CAP):
        cand[(kind, cap, t, k, d)] = apply(lp[(kind, t, cap)], t, k, d)
ug = np.unique(groups)
fold_of = dict(zip(ug, np.random.default_rng(1).permutation(len(ug)) % 5))
fold = np.array([fold_of[g] for g in groups])
res = {}
for fam in ["ctrl", "agree2", "agree3"]:
    keys = [k for k in cand if k[0] in (fam, "none")]
    best = max(keys, key=lambda k: ba(cand[k]))
    nest = pipe.copy()
    for f in range(5):
        trm = fold != f
        g = max(keys, key=lambda k: ba(cand[k], trm))
        print(f"  {fam} fold {f}: picked {g}")
        nest[~trm] = cand[g][~trm]
    lo, hi = boot(nest, pipe)
    res[fam] = nest
    print(f"{fam}: best on all rows {best} {ba(cand[best]):.4f}; nested {ba(nest):.4f} vs start {ba(pipe):.4f}: "
          f"{ba(nest) - ba(pipe):+.4f} [{lo:+.4f}, {hi:+.4f}]")
for fam in ["agree2", "agree3"]:
    lo, hi = boot(res[fam], res["ctrl"])
    print(f"{fam} vs control (the pseudo-label effect): {ba(res[fam]) - ba(res['ctrl']):+.4f} [{lo:+.4f}, {hi:+.4f}]")
