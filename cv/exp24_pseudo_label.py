"""exp24 (idea 1): learn from the test passages themselves — pseudo-labelling at the stacking level.

Simulation on host train: 2 prompt-folds play "train" (labelled, ~1,080 rows), the other 3 play "test" (~1,620 rows,
the real 2,699 : 4,000 ratio). Stacker = scaled multinomial LR on the 5 public readers' log-probs + PB-115 GLM features
(the local stand-in for V27's stack). Pseudo-labelling: predict "test", add rows whose top probability >= tau with
weight w to the labelled set, refit, predict again (R rounds). The "test" side is also redrawn with uneven class mixes
(Dirichlet alpha 5 and 1), since a self-training loop can drift towards the classes it already predicts most.

    python cv/exp24_pseudo_label.py
"""
import sys, itertools, numpy as np; sys.path.insert(0, 'cv')
from oofkit import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

tr, labels, y, lps, pb = load()
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
X = np.hstack([lps[f'{m}__stage1_on_train'] for m in MEMBERS] + [pb['chatc'][cols].values.astype(float)])
F = folds(tr, 0)
fold_of = np.zeros(len(y), int)
for k, (_, b) in enumerate(F):
    fold_of[b] = k


def fit(Xa, ya, wa, C=0.1):
    sc = StandardScaler().fit(Xa)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Xa), ya, sample_weight=wa)
    return lambda Z: m.predict_proba(sc.transform(Z))


def run(L, U, tau, w, rounds):
    p = fit(X[L], y[L], np.ones(len(L)))(X[U])
    for _ in range(rounds):
        sel = p.max(1) >= tau
        if sel.sum() == 0:
            break
        Xa = np.vstack([X[L], X[U][sel]]); ya = np.r_[y[L], p[sel].argmax(1)]
        wa = np.r_[np.ones(len(L)), np.full(sel.sum(), w)]
        p = fit(Xa, ya, wa)(X[U])
    return p.argmax(1), (p.max(1) >= tau).mean()


SETTINGS = [(None, 0, 0)] + [(tau, w, r) for tau in (0.5, 0.7, 0.9) for w in (0.3, 1.0) for r in (1, 2)]
rng = np.random.default_rng(0)
draws = []  # (L, U, mix)
for tr_f in itertools.combinations(range(5), 2):
    L = np.where(np.isin(fold_of, tr_f))[0]; U_all = np.where(~np.isin(fold_of, tr_f))[0]
    draws.append((L, U_all, "even"))
    for al in (5, 1):
        for _ in range(2):
            keep = rng.dirichlet([al] * 18); keep /= keep.max()
            draws.append((L, U_all[rng.random(len(U_all)) < keep[y[U_all]]], f"a{al}"))
print(f"{len(draws)} simulated train/test splits; labelled ~{len(draws[0][0])}, test ~{len(draws[0][1])} (even)", flush=True)

res = {}
for s in SETTINGS:
    for L, U, mix in draws:
        pred, cov = run(L, U, *s) if s[0] is not None else (fit(X[L], y[L], np.ones(len(L)))(X[U]).argmax(1), 0.0)
        res.setdefault((s, mix), []).append((BA(y[U], pred), cov))
    base = {mix: np.mean([b for b, _ in res[(SETTINGS[0], mix)]]) for mix in ("even", "a5", "a1")}
    if s[0] is None:
        print("base BA  " + "  ".join(f"{m}:{v:.4f}" for m, v in base.items()), flush=True)
    else:
        print(f"tau {s[0]} w {s[1]} rounds {s[2]}: " + "  ".join(
            f"{m}:{np.mean([b for b, _ in res[(s, m)]]) - base[m]:+.4f}" for m in ("even", "a5", "a1"))
            + f"   (pseudo-labelled share {np.mean([c for _, c in res[(s, 'even')]]):.2f})", flush=True)
