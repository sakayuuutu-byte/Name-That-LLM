"""exp32: stricter re-check of the claim "soft Sinkhorn (0.30, target mix 0.35) is a Private risk".

exp12 judged it on ~450-row samples (m=3 per prompt) thinned by Dirichlet mixes as extreme as alpha 1 / 0.3.
Here the simulated test has the real size (public 1600 rows, private 2400 rows), bootstrapped per class from the
cross-fitted stacker OOF, with per-class counts from Dirichlet(alpha) over a wide range of unevenness
(alpha 100 = nearly equal counts ... alpha 2 = very unequal). The median max/min count ratio is printed so each alpha
reads as "how unequal". Delta = BA(Sinkhorn 0.30) - BA(plain argmax) on the same rows.
    python cv/exp32_sinkhorn_recheck.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA


def decide_scores(P, y_train, w, rho):  # same as exp12 / the 0.737 notebook's infer.py
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    prior = np.bincount(y_train, minlength=18).astype(float) + 1.0; prior /= prior.sum()
    target = np.clip((1 - rho) * marg + rho * prior, 1e-6, None); target /= target.sum()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - w) * np.log(P + 1e-12) + w * np.log(Q + 1e-12)


tr, labels, y, lps, _ = load()
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
byc = [np.where(y == c)[0] for c in range(18)]
print('size  alpha  max/min |  delta mean  [10%, 90%]   share of draws < 0')
for seed in range(2):
    P = np.exp(log_softmax(stack_oof(S, y, folds(tr, seed))))
    rng = np.random.default_rng(seed)
    for n in (1600, 2400):
        for al in (None, 100, 30, 10, 5, 2):
            d, ratio = [], []
            for _ in range(40):
                p = np.ones(18) / 18 if al is None else rng.dirichlet([al] * 18)
                cnt = np.maximum(1, rng.multinomial(n, p))
                ratio.append(cnt.max() / cnt.min())
                idx = np.concatenate([rng.choice(byc[c], cnt[c], replace=True) for c in range(18)])
                d.append(BA(y[idx], decide_scores(P[idx], y, 0.30, 0.35).argmax(1)) - BA(y[idx], P[idx].argmax(1)))
            d = np.array(d)
            print(f'{n:5d} {str(al):>5}  {np.median(ratio):7.1f} | {d.mean():+.4f}  [{np.quantile(d, .1):+.4f}, {np.quantile(d, .9):+.4f}]  {np.mean(d < 0):.2f}   (seed {seed})')
