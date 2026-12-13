"""exp12: the 0.737 notebook's soft Sinkhorn (infer.py decide_scores: --sinkhorn 0.30, --sinkhorn_target_mix 0.35).
Column marginals are pulled toward 0.65 * the batch's own predicted mix + 0.35 * the train prior, then blended 30% in
log space. Scored on cross-fitted stacker log-probs under test-like shapes, including strongly uneven mixes.
    python cv/exp12_soft_sinkhorn.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA, robust_eval


def decide_scores(P, y_train, w, rho):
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
res = {}
for seed in range(3):
    P = np.exp(log_softmax(stack_oof(S, y, folds(tr, seed))))
    for w, rho in ((0.0, 0.35), (0.15, 0.35), (0.30, 0.35), (0.30, 0.0), (0.30, 1.0), (0.5, 0.35)):
        r = robust_eval(tr, y, lambda idx: decide_scores(P[idx], y, w, rho).argmax(1), alphas=(None, 5, 1, 0.3),
                        m_per_prompt=(18, 3), draws=15, seed=seed)
        for k, v in r.items():
            res.setdefault((w, rho), {}).setdefault(k, []).append(v)
conds = list(res[(0.0, 0.35)])
print('BA (stacker OOF) by shape: m answers per prompt / Dirichlet alpha of the model mix (None = even, 0.3 = very uneven)')
print('  w    rho  | ' + ' '.join(f'm{m}/a{a}'.rjust(10) for m, a in conds) + ' |   mean')
for k, d in res.items():
    v = [np.mean(d[c]) for c in conds]
    print(f'{k[0]:4.2f} {k[1]:5.2f} | ' + ' '.join(f'{x:10.4f}' for x in v) + f' | {np.mean(v):.4f}')
