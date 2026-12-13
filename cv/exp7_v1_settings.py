"""exp7: compare V1 GLM settings with the REAL V1 code of the 0.734 notebook, on train, cross-fitted.

What is real here:
  - the PB-115 GLM head (same 115 features from lumibee/ntl-prefixb-full-115, same LR C=0.025 + 3-seed LGB, 55/45 mix),
    but fitted on the training folds only and applied to the held-out fold (the notebook fits on all train, predicts test);
  - compute_hybrid_delta / marginal_logodds imported from the notebook's own stage file (cell 29), W and entropy_ref
    from its ll_model.json (cell 30 payload);
  - the selection (top max-cover rows by p(glm-5.3)+p(glm-5.3-flash)) and the tail ramp, copied from main().
What is NOT real: the base logits. The notebook's base (S10 + native + sibling ...) has no out-of-fold version, so the
base here is the cross-fitted stacker of the public OOF readers (or another base, --base). Time limits are ignored.

    python cv/exp7_v1_settings.py <pb115_dir> [--base stack|sum|q14_seth] [--seeds 3] [--draws 8]
"""
import argparse, base64, io, json, re, sys, tarfile, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, ROOT, BA

NB = Path(ROOT) / '0-734-glm-ramp-class-tagged-gpt-sibling-lm.ipynb'


def extract_v1(out):
    out.mkdir(parents=True, exist_ok=True)
    cells = json.load(open(NB))['cells']
    src = lambda i: ''.join(cells[i]['source'])
    (out / 'v1_stage.py').write_text(src(29).split('\n', 1)[1])          # drop the %%writefile line
    raw = base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', src(30)).group(1))
    tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz').extract('ll_model.json', out, filter='data')
    spec = importlib.util.spec_from_file_location('v1_stage', out / 'v1_stage.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod, json.loads((out / 'll_model.json').read_text())


def head_oof(X, y, F, n_cls=18):
    """The notebook's fit_and_predict_pb115 18-class head, cross-fitted."""
    ll = np.zeros((len(y), n_cls))
    for a, b in F:
        sc = StandardScaler().fit(X[a]); Xa, Xb = sc.transform(X[a]), sc.transform(X[b])
        p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(Xa, y[a]).predict_proba(Xb)
        p_lgb = np.mean([lgb.LGBMClassifier(
            objective='multiclass', num_class=n_cls, n_estimators=220, learning_rate=0.03, num_leaves=15,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            random_state=sd, verbose=-1, n_jobs=4).fit(Xa, y[a]).predict_proba(Xb) for sd in (42, 1042, 2042)], 0)
        ll[b] = np.log(np.clip(0.55 * p_lr + 0.45 * p_lgb, 1e-8, 1.0))
    return ll


def v1_post(v1, mdl, labels, zl, ll, alpha, ramp_w, cover):
    """main() of the stage after the likelihoods are known, on one 'test set' (the rows given)."""
    n = len(zl)
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    mass = np.exp(zl[:, g]).sum(1)
    order = np.argsort(-mass, kind='stable')
    n_sel = int(cover * n)
    if n_sel == 0:
        return zl
    sel = np.sort(order[:n_sel])
    l = ll[sel]
    delta, ci = v1.compute_hybrid_delta(zl, l, labels, mdl['W'], mdl['entropy_ref'], hybrid_alpha=alpha)
    pos = np.empty(n, dtype=int); pos[order] = np.arange(n)
    ramp = np.clip((pos[sel] / n - .30) / .10, 0., 1.)
    if ramp_w and np.any(ramp):
        delta = delta + ramp_w * ramp[:, None] * (ci['w3'] * v1.marginal_logodds(l, labels) - ci['w18'] * l)
    out = zl.copy(); out[sel] = zl[sel] + delta
    return out


def subsets(tr, y, seed, draws, conds=((18, None), (18, 5), (18, 1), (3, None), (3, 5), (3, 1))):
    """Same test-like row subsets as oofkit.robust_eval, returned so every setting is scored on identical rows."""
    rng = np.random.default_rng(seed); gidx = list(tr.groupby('prompt_id').indices.values()); out = {}
    for m, al in conds:
        out[(m, al)] = []
        for _ in range(draws if (m < 18 or al is not None) else 1):
            keep = np.ones(18) if al is None else rng.dirichlet([al] * 18); keep = keep / keep.max()
            idx = np.concatenate([rng.choice(v, min(m, len(v)), replace=False) for v in gidx])
            out[(m, al)].append(idx[rng.random(len(idx)) < keep[y[idx]]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pb115_dir'); ap.add_argument('--base', default='stack')
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--draws', type=int, default=8)
    a = ap.parse_args()
    v1, mdl = extract_v1(Path('/tmp/exp7_v1'))
    tr, labels, y, lps, _ = load()
    D = Path(a.pb115_dir); spec = json.loads((D / 'spec.json').read_text())
    feats = {t: pd.read_csv(D / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[tr.id] for t in ('flash', 'glm53')}
    X = np.hstack([v1.build_54_matrix(feats, tr.id.tolist(), spec['features_54'], spec['diff_features']),
                   pd.read_parquet(D / 'paired_token_features.parquet').loc[tr.id][spec['features_61']].to_numpy(np.float64)])
    assert X.shape == (len(tr), 115) and np.isfinite(X).all()
    S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)

    grid = [(0.0, 0.0, 0.0)]                                   # no V1
    for cov in (0.2, 0.3, 0.4, 0.6, 1.0):
        for al in (0.0, 0.2, 0.35, 0.5):
            grid.append((al, 0.0, cov))
            if cov > 0.3:
                grid.append((al, 0.10, cov))
    ref = (0.35, 0.0, 0.4)                                     # the robust notebook's setting
    scores = {g: {} for g in grid}
    t0 = time.time()
    for seed in range(a.seeds):
        F = folds(tr, seed)
        zb = {'stack': lambda: stack_oof(S, y, F), 'sum': lambda: S}.get(a.base, lambda: lps[f'{a.base}__stage1_on_train'])()
        zl = log_softmax(zb)
        ll = head_oof(X, y, F)
        print(f'seed {seed}: head OOF BA {BA(y, ll.argmax(1)):.4f}  base BA {BA(y, zl.argmax(1)):.4f}  ({time.time()-t0:.0f}s)', flush=True)
        for cond, idxs in subsets(tr, y, seed, a.draws).items():
            for idx in idxs:
                z = log_softmax(zl[idx])
                for g in grid:
                    scores[g].setdefault(cond, []).append(BA(y[idx], v1_post(v1, mdl, labels, z, ll[idx], *g).argmax(1)))
    conds = list(scores[grid[0]])
    print(f'\nbase={a.base}  mean BA per condition (m = answers per prompt, a = Dirichlet mix, None = even)')
    print('alpha ramp cover | ' + ' '.join(f'm{m}/a{al}'.rjust(10) for m, al in conds) + ' |   mean  diff_vs_ref ± 2se')
    R = np.concatenate([scores[ref][c] for c in conds])
    for g in grid:
        v = np.concatenate([scores[g][c] for c in conds]); d = v - R
        print(f'{g[0]:5.2f} {g[1]:4.2f} {g[2]:5.2f} | ' + ' '.join(f'{np.mean(scores[g][c]):10.4f}' for c in conds)
              + f' | {v.mean():.4f}  {d.mean():+.4f} ± {2*d.std(ddof=1)/np.sqrt(len(d)):.4f}' + ('  <- ref' if g == ref else ''))


if __name__ == '__main__':
    main()
