"""exp10: how much does "comparing answers to the same prompt" add, and how fragile is it?

Base: cross-fitted stacker log-probs (5 readers). For true prompt groups cut to m answers (and an uneven model mix), compare
  indep      : argmax per answer (no comparison)
  exact      : exact posterior under "each author answers at most once per prompt" (cv/prompt_dp.py, kirilltym's DP)
  half       : 50/50 probability mix of indep and exact (kirilltym's rule for big groups)
with temperature T on the log-probs, and with group errors: a fraction of each group replaced by answers from another prompt
(the test has no prompt ids, groups are inferred).
    python cv/exp10_compare_in_groups.py [--draws 6]
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA
from prompt_dp import distinct_marginals


def decide(z, groups, how, T):
    p = np.exp(log_softmax(z / T))
    if how == 'indep':
        return p.argmax(1)
    out = p.copy()
    for g in groups:
        if len(g) < 2:
            continue
        q = distinct_marginals(np.log(np.clip(p[g], 1e-12, 1)))
        out[g] = q if how == 'exact' else 0.5 * q + 0.5 * p[g]
    return out.argmax(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=6); a = ap.parse_args()
    tr, labels, y, lps, _ = load()
    S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
    gidx = list(tr.groupby('prompt_id').indices.values())
    res = {}
    for seed in range(3):
        z = stack_oof(S, y, folds(tr, seed)); rng = np.random.default_rng(seed)
        for m in (2, 3, 5, 9, 18):
            for mix in ('even', 'uneven'):
                for bad in (0.0, 0.34):
                    for _ in range(a.draws):
                        keep = np.ones(18) if mix == 'even' else rng.dirichlet([1.0] * 18)
                        keep = keep / keep.max()
                        groups = []
                        for v in gidx:
                            s = rng.choice(v, min(m, len(v)), replace=False)
                            s = s[rng.random(len(s)) < keep[y[s]]]
                            if len(s):
                                groups.append(list(s))
                        if bad > 0:                     # move a share of every group's members to the next group
                            moved = [[x for x in g if rng.random() < bad] for g in groups]
                            groups = [[x for x in g if x not in mv] + moved[(i + 1) % len(groups)]
                                      for i, (g, mv) in enumerate(zip(groups, moved))]
                            groups = [g[:18] for g in groups if g]
                        idx = np.concatenate([np.array(g) for g in groups])
                        pos = {r: k for k, r in enumerate(idx)}
                        gl = [[pos[r] for r in g] for g in groups]
                        for how in ('indep', 'exact', 'half'):
                            for T in ((1.0,) if how == 'indep' else (1.0, 1.5, 2.5)):
                                res.setdefault((m, mix, bad, how, T), []).append(BA(y[idx], decide(z[idx], gl, how, T)))
        print('seed', seed, 'done', flush=True)
    print('\nBA by answers per prompt (m), model mix, share of each group that belongs to another prompt (bad)')
    print(' m  mix     bad |  indep | exact T1  T1.5  T2.5 | half T1  T1.5  T2.5')
    for m in (2, 3, 5, 9, 18):
        for mix in ('even', 'uneven'):
            for bad in (0.0, 0.34):
                r = lambda h, T: np.mean(res[(m, mix, bad, h, T)])
                print(f'{m:2d}  {mix:6s} {bad:.2f} | {r("indep",1.0):.4f} | ' + ' '.join(f'{r("exact",T):.4f}' for T in (1.0, 1.5, 2.5))
                      + ' | ' + ' '.join(f'{r("half",T):.4f}' for T in (1.0, 1.5, 2.5)))


if __name__ == '__main__':
    main()
