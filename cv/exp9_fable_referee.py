"""exp9: a Fable-vs-GLM referee.

Finding (see RESULTS.md): under both GLM models, Claude texts are almost as likely as GLM's own; Claude Fable 5 is the
2nd most GLM-like author (its median token log-prob is even higher than GLM-5.3's own). After the V1 stage, GLM-5.3 vs
Flash is solved (0 swaps) but Fable recall stays ~0.58: 34 Fable rows still go to a GLM. Yet single paired features
(flash minus glm53 log-prob t-stat) separate Fable from GLM-5.3 at AUC 0.92. The 18-class head spends its capacity on
16 other classes; a dedicated 3-way referee may not.

Referee: on rows the V1 stage read whose current answer is Fable, GLM-5.3 or Flash, a 3-class LR (fitted on train folds,
rows of those 3 true classes only) on [115 paired features, the 3 current log-probs] re-decides among the three. Its
log-probs are added with weight w to the 3 current logits (other classes untouched).
    python cv/exp9_fable_referee.py <pb115_dir> [--base stack|sum] [--seeds 3] [--draws 8]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA
from exp7_v1_settings import extract_v1, head_oof, v1_post, subsets
from exp8_glm_offset import glm_shift_subsets

FAM = ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash']


def referee_fit(X, Z, y, rows, fi, C):
    sc = StandardScaler().fit(np.hstack([X[rows], Z[rows][:, fi]]))
    m = LogisticRegression(C=C, max_iter=2000, class_weight='balanced').fit(
        sc.transform(np.hstack([X[rows], Z[rows][:, fi]])), np.searchsorted(fi, y[rows]) if False else [fi.index(v) for v in y[rows]])
    return sc, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pb115_dir'); ap.add_argument('--base', default='stack')
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--draws', type=int, default=8)
    a = ap.parse_args()
    v1, mdl = extract_v1(Path('/tmp/exp7_v1'))
    tr, labels, y, lps, _ = load(); L = np.array(labels)
    D = Path(a.pb115_dir); spec = json.loads((D / 'spec.json').read_text())
    feats = {t: pd.read_csv(D / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[tr.id] for t in ('flash', 'glm53')}
    X = np.hstack([v1.build_54_matrix(feats, tr.id.tolist(), spec['features_54'], spec['diff_features']),
                   pd.read_parquet(D / 'paired_token_features.parquet').loc[tr.id][spec['features_61']].to_numpy(np.float64)])
    S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
    fi = [labels.index(c) for c in FAM]; g = fi[1:]
    WS, CS = (0.0, 0.5, 1.0, 2.0, 99.0), (0.05, 0.3)
    scores, recall = {}, {}
    t0 = time.time()
    for seed in range(a.seeds):
        F = folds(tr, seed)
        zl = log_softmax(stack_oof(S, y, F) if a.base == 'stack' else S)
        ll = head_oof(X, y, F)
        Z = v1_post(v1, mdl, labels, zl, ll, 0.35, 0.0, 0.40)          # the robust V1 result on all train rows
        mass = np.exp(zl[:, g]).sum(1); inq = np.zeros(len(y), bool); inq[np.argsort(-mass)[:int(.4 * len(y))]] = True
        R = np.zeros((len(y), 3))                                       # cross-fitted referee log-probs
        Rs = {C: np.zeros((len(y), 3)) for C in CS}
        for tr_i, te_i in F:
            fit_rows = tr_i[np.isin(y[tr_i], fi)]
            for C in CS:
                sc, m = referee_fit(X, Z, y, fit_rows, fi, C)
                Rs[C][te_i] = m.predict_log_proba(sc.transform(np.hstack([X[te_i], Z[te_i][:, fi]])))
        act = inq & np.isin(Z.argmax(1), fi)
        print(f'seed {seed}: referee acts on {act.sum()} rows ({time.time()-t0:.0f}s)', flush=True)
        subs = {**subsets(tr, y, seed, a.draws), **glm_shift_subsets(tr, y, seed, a.draws, g)}
        for C in CS:
            for w in WS:
                Zr = Z.copy()
                if w > 0:
                    Zr[np.ix_(act, fi)] = (Z[np.ix_(act, fi)] + w * Rs[C][act]) if w < 99 else Rs[C][act] + 50
                p = Zr.argmax(1)
                recall.setdefault((C, w), []).append([float((p[y == i] == i).mean()) for i in fi])
                for cond, idxs in subs.items():
                    for idx in idxs:
                        scores.setdefault((C, w), {}).setdefault(cond, []).append(BA(y[idx], p[idx]))
    conds = list(scores[(CS[0], 0.0)])
    ref = (CS[0], 0.0)
    print(f'\nbase={a.base}; w=0 is the robust V1 result, w=99 lets the referee decide alone among the 3')
    print('   C     w | recall fable/glm/flash | ' + ' '.join(str(c).replace(' ', '')[:9].rjust(9) for c in conds) + ' |   mean  diff±2se')
    Rv = np.concatenate([scores[ref][c] for c in conds])
    for k in scores:
        v = np.concatenate([scores[k][c] for c in conds]); d = v - Rv; rc = np.mean(recall[k], 0)
        print(f'{k[0]:5.2f} {k[1]:5.1f} | {rc[0]:.3f} {rc[1]:.3f} {rc[2]:.3f}      | ' + ' '.join(f'{np.mean(scores[k][c]):9.4f}' for c in conds)
              + f' | {v.mean():.4f} {d.mean():+.4f}±{2*d.std(ddof=1)/np.sqrt(len(d)):.4f}')


if __name__ == '__main__':
    main()
