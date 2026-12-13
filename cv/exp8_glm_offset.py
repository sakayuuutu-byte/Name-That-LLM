"""exp8: the 0.737 notebook's shared GLM offset (kirilltym, GLM_OFFSET), tested for robustness.

The offset subtracts GLM_OFFSET * w3 from both GLM logits on the rows the likelihood stage read (v1_stage.adjust_glm in
lora-glm-exact-prompt-matching-in-2-18-sets.ipynb, cell 49). It halves the GLM family odds there, so it is a prior shift:
right when the test has as few GLM answers as train, wrong when it has more. We score it on the usual test-like subsets
plus two targeted ones: GLM answers kept at 0.4x and boosted to ~2.5x of the train share.

Reuses exp7 (the real V1 code of the 0.734 notebook; the 0.737 stage has the same hybrid delta and ramp).
    python cv/exp8_glm_offset.py <pb115_dir> [--feat lumibee|int4] [--base stack|sum] [--seeds 3] [--draws 8]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA, EXT
from exp7_v1_settings import extract_v1, head_oof, v1_post, subsets
import json


def post_offset(v1, mdl, labels, zl, ll, alpha, ramp_w, cover, off):
    out = v1_post(v1, mdl, labels, zl, ll, alpha, ramp_w, cover)
    if off <= 0 or alpha <= 0:
        return out
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    mass = np.exp(zl[:, g]).sum(1); order = np.argsort(-mass, kind='stable')
    sel = np.sort(order[:int(cover * len(zl))])
    w3 = 1.2 / v1.match_temperature(zl, 0.90)            # cal_info['w3'] with the default marg_w / marg_href
    out[np.ix_(sel, g)] -= off * w3
    return out


def glm_shift_subsets(tr, y, seed, draws, g):
    rng = np.random.default_rng(seed + 100); gidx = list(tr.groupby('prompt_id').indices.values()); out = {}
    for name, keep_glm, keep_other in (('glm x0.4', 0.4, 1.0), ('glm x2.5', 1.0, 0.4)):
        out[name] = []
        for _ in range(draws):
            idx = np.concatenate([rng.choice(v, min(6, len(v)), replace=False) for v in gidx])
            keep = np.where(np.isin(y[idx], g), keep_glm, keep_other)
            out[name].append(idx[rng.random(len(idx)) < keep])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pb115_dir'); ap.add_argument('--feat', default='lumibee'); ap.add_argument('--base', default='stack')
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--draws', type=int, default=8)
    a = ap.parse_args()
    v1, mdl = extract_v1(Path('/tmp/exp7_v1'))
    tr, labels, y, lps, pb = load()
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    if a.feat == 'int4':
        X = np.nan_to_num(pb['int4_d9'].values.astype(float))
    else:
        D = Path(a.pb115_dir); spec = json.loads((D / 'spec.json').read_text())
        feats = {t: pd.read_csv(D / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[tr.id] for t in ('flash', 'glm53')}
        X = np.hstack([v1.build_54_matrix(feats, tr.id.tolist(), spec['features_54'], spec['diff_features']),
                       pd.read_parquet(D / 'paired_token_features.parquet').loc[tr.id][spec['features_61']].to_numpy(np.float64)])
    S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
    grid = [(al, rw, 0.40, off) for al, rw in ((0.35, 0.0), (0.55, 0.10)) for off in (0.0, 0.25, 0.50, 0.75)]
    ref = (0.35, 0.0, 0.40, 0.0)
    scores = {gg: {} for gg in grid}; glm_picks = {gg: [] for gg in grid}; t0 = time.time()
    for seed in range(a.seeds):
        F = folds(tr, seed)
        zl = log_softmax(stack_oof(S, y, F) if a.base == 'stack' else S)
        ll = head_oof(X, y, F)
        print(f'seed {seed}: head BA {BA(y, ll.argmax(1)):.4f} ({time.time()-t0:.0f}s)', flush=True)
        for gg in grid:
            p = post_offset(v1, mdl, labels, zl, ll, *gg).argmax(1)
            glm_picks[gg].append(int(np.isin(p, g).sum()))
        subs = {**subsets(tr, y, seed, a.draws), **glm_shift_subsets(tr, y, seed, a.draws, g)}
        for cond, idxs in subs.items():
            for idx in idxs:
                z = log_softmax(zl[idx])
                for gg in grid:
                    scores[gg].setdefault(cond, []).append(BA(y[idx], post_offset(v1, mdl, labels, z, ll[idx], *gg).argmax(1)))
    conds = list(scores[grid[0]])
    print(f'\nfeat={a.feat} base={a.base}; true GLM answers in train: {int(np.isin(y, g).sum())}')
    print('alpha ramp offset | GLM picks | ' + ' '.join(str(c).replace(' ', '')[:10].rjust(10) for c in conds) + ' |   mean  diff±2se')
    R = np.concatenate([scores[ref][c] for c in conds])
    for gg in grid:
        v = np.concatenate([scores[gg][c] for c in conds]); d = v - R
        print(f'{gg[0]:5.2f} {gg[1]:4.2f} {gg[3]:6.2f} | {np.mean(glm_picks[gg]):9.0f} | ' + ' '.join(f'{np.mean(scores[gg][c]):10.4f}' for c in conds)
              + f' | {v.mean():.4f} {d.mean():+.4f}±{2*d.std(ddof=1)/np.sqrt(len(d)):.4f}' + ('  <- ref' if gg == ref else ''))


if __name__ == '__main__':
    main()
