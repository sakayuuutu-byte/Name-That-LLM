#!/usr/bin/env python3
# PB115 GLM features and head, used for the train features and in the notebook for the test rows.
# The 115 features are LumiBee's public PB115 set (lumibee/ntl-prefixb-full-115, CC0), with feature code from estopadilla's
# GLM likelihood stage features.py and the public v1_token_features.py, reproduced here: per model 24 summary features of the
# per-token log-prob lp, entropy H, second moment m2 = E[log p^2] and rank of the true token (0 = top-1), 6 differences
# between the models, 13 more per model (head/tail 32, high- and low-entropy splits, z quantiles) and 35 token-aligned paired
# features. Scores come from score_stream --moments 2 (columns lp, H, m2, rank), first max_tokens tokens of the passage.
# Head: 18-class logistic regression (C 0.025) 55% plus gradient boosting 45% on standardized features, then the 3 columns the
# fusion reads: the glm-5.3 and glm-5.3-flash marginal log-odds against the other 16 and the claude-fable-5 log-prob.
import numpy as np
F54 = ['n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min', 'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100', 'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
DIFF = ['lp_mean', 'lp_q50', 'ent_mean', 'top1', 'logrank_mean', 'fdg']
X13 = ['lp_head32', 'lp_tail32', 'fdg_head32', 'fdg_tail32', 'lp_hi_ent', 'z_hi_ent', 'top1_hi_ent', 'logrk_hi_ent', 'lp_lo_ent', 'z_lo_ent', 'z_q10', 'z_q50', 'z_q90']
P35 = ['dlp_mean', 'dlp_std', 'dlp_tstat', 'dlp_pos', 'dlp_big_pos', 'dlp_big_neg', 'dlp_q10', 'dlp_q25', 'dlp_q50', 'dlp_q75', 'dlp_q90', 'dlp_first', 'dlp_second', 'dlp_head32', 'dlp_tail32', 'excl_t1_f', 'excl_t1_g', 'both_t1', 'excl_t1_diff', 'excl_t5_f', 'excl_t5_g', 'excl_t5_diff', 'dlrk_mean', 'dlrk_std', 'dlrk_tstat', 'dz_mean', 'dz_std', 'dz_tstat', 'dz_pos', 'dent_mean', 'dent_std', 'dent_pos', 'dlp_hi_ent', 'dlp_hi_ent_pos', 'dz_hi_ent']
NAMES = [f'flash:{k}' for k in F54] + [f'glm53:{k}' for k in F54] + [f'd:{k}' for k in DIFF] + [f'flash:{k}' for k in X13] + [f'glm53:{k}' for k in X13] + [f'p:{k}' for k in P35]

def one(s, n_chars):
    lp, h, m2, rank = (s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64), s[:, 3])
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-09)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]) if n else np.zeros(6)
    return {'n_tok': n, 'lp_mean': lp.mean(), 'lp_std': lp.std(), 'lp_q05': q[0], 'lp_q10': q[1], 'lp_q25': q[2], 'lp_q50': q[3], 'lp_q75': q[4], 'lp_q90': q[5], 'lp_min': lp.min(), 'ent_mean': h.mean(), 'ent_std': h.std(), 'fdg': (lp + h).sum() / np.sqrt(var.sum()), 'surprise_mean': (-lp - h).mean(), 'z_mean': ((lp + h) / np.sqrt(var)).mean(), 'logrank_mean': np.log1p(rank).mean(), 'top1': (rank == 0).mean(), 'top5': (rank < 5).mean(), 'top20': (rank < 20).mean(), 'rank_ge100': (rank >= 100).mean(), 'lp_mean_first': lp[:half].mean(), 'lp_mean_second': lp[half:].mean() if n > half else lp.mean(), 'bpc': -lp.sum() / max(n_chars, 1) / np.log(2), 'tok_per_char': n / max(n_chars, 1)}

def single_extra(s):
    lp, h, m2, rk = (s[:, c].astype(np.float64) for c in range(4))
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-09)
    sd = np.sqrt(var)
    z = (lp + h) / sd
    k32 = min(32, n)
    hi = h > 1.5
    lo = ~hi
    zq = np.quantile(z, [0.1, 0.5, 0.9])
    _m = lambda a, m, fb: float(a[m].mean()) if m.any() else float(fb)
    return {'lp_head32': lp[:k32].mean(), 'lp_tail32': lp[-k32:].mean(), 'fdg_head32': (lp[:k32] + h[:k32]).sum() / np.sqrt(var[:k32].sum()), 'fdg_tail32': (lp[-k32:] + h[-k32:]).sum() / np.sqrt(var[-k32:].sum()), 'lp_hi_ent': _m(lp, hi, lp.mean()), 'z_hi_ent': _m(z, hi, z.mean()), 'top1_hi_ent': _m((rk == 0).astype(np.float64), hi, (rk == 0).mean()), 'logrk_hi_ent': _m(np.log1p(rk), hi, np.log1p(rk).mean()), 'lp_lo_ent': _m(lp, lo, lp.mean()), 'z_lo_ent': _m(z, lo, z.mean()), 'z_q10': zq[0], 'z_q50': zq[1], 'z_q90': zq[2]}

def paired(sf, sg):
    n = min(len(sf), len(sg))
    sf, sg = (sf[:n], sg[:n])
    lpf, hf, m2f, rkf = (sf[:, c].astype(np.float64) for c in range(4))
    lpg, hg, m2g, rkg = (sg[:, c].astype(np.float64) for c in range(4))
    zf = (lpf + hf) / np.sqrt(np.maximum(m2f - hf * hf, 1e-09))
    zg = (lpg + hg) / np.sqrt(np.maximum(m2g - hg * hg, 1e-09))
    dlp = lpf - lpg
    dlrk = np.log1p(rkf) - np.log1p(rkg)
    dz = zf - zg
    dent = hf - hg
    sqn = np.sqrt(float(n))
    dq = np.quantile(dlp, [0.1, 0.25, 0.5, 0.75, 0.9])
    half = max(n // 2, 1)
    k32 = min(32, n)
    hi = 0.5 * (hf + hg) > 1.5
    ex1f = float(((rkf == 0) & (rkg > 0)).mean())
    ex1g = float(((rkg == 0) & (rkf > 0)).mean())
    ex5f = float(((rkf < 5) & (rkg >= 5)).mean())
    ex5g = float(((rkg < 5) & (rkf >= 5)).mean())
    return {'dlp_mean': dlp.mean(), 'dlp_std': dlp.std(), 'dlp_tstat': dlp.mean() * sqn / (dlp.std() + 1e-06), 'dlp_pos': (dlp > 0).mean(), 'dlp_big_pos': (dlp > 1).mean(), 'dlp_big_neg': (dlp < -1).mean(), 'dlp_q10': dq[0], 'dlp_q25': dq[1], 'dlp_q50': dq[2], 'dlp_q75': dq[3], 'dlp_q90': dq[4], 'dlp_first': dlp[:half].mean(), 'dlp_second': dlp[half:].mean() if n > half else dlp.mean(), 'dlp_head32': dlp[:k32].mean(), 'dlp_tail32': dlp[-k32:].mean(), 'excl_t1_f': ex1f, 'excl_t1_g': ex1g, 'both_t1': float(((rkf == 0) & (rkg == 0)).mean()), 'excl_t1_diff': ex1f - ex1g, 'excl_t5_f': ex5f, 'excl_t5_g': ex5g, 'excl_t5_diff': ex5f - ex5g, 'dlrk_mean': dlrk.mean(), 'dlrk_std': dlrk.std(), 'dlrk_tstat': dlrk.mean() * sqn / (dlrk.std() + 1e-06), 'dz_mean': dz.mean(), 'dz_std': dz.std(), 'dz_tstat': dz.mean() * sqn / (dz.std() + 1e-06), 'dz_pos': (dz > 0).mean(), 'dent_mean': dent.mean(), 'dent_std': dent.std(), 'dent_pos': (dent > 0).mean(), 'dlp_hi_ent': dlp[hi].mean() if hi.any() else dlp.mean(), 'dlp_hi_ent_pos': (dlp[hi] > 0).mean() if hi.any() else (dlp > 0).mean(), 'dz_hi_ent': dz[hi].mean() if hi.any() else dz.mean()}

def features(sf, sg, n_chars, max_tokens=160):
    sf, sg = (np.asarray(sf, np.float64)[:max_tokens], np.asarray(sg, np.float64)[:max_tokens])
    a, b = (one(sf, n_chars), one(sg, n_chars))
    d = {f'flash:{k}': v for k, v in a.items()}
    d.update({f'glm53:{k}': v for k, v in b.items()})
    for k in DIFF:
        d[f'd:{k}'] = a[k] - b[k]
    d.update({f'flash:{k}': v for k, v in single_extra(sf).items()})
    d.update({f'glm53:{k}': v for k, v in single_extra(sg).items()})
    d.update({f'p:{k}': v for k, v in paired(sf, sg).items()})
    return np.array([float(d[k]) for k in NAMES])

def parse_m2(line):
    i, *c = line.rstrip('\n').split('\t')
    cols = [np.array([float(z) for z in v.split()]) for v in c]
    assert len(cols) == 4 and len({len(x) for x in cols}) == 1, f'{i}: {len(cols)} columns'
    return (i, np.stack(cols, 1))

def head_fit(X, y, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    a = sc.transform(X)
    lr = LogisticRegression(C=0.025, max_iter=2000).fit(a, y)
    gb = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=5.0, random_state=seed).fit(a, y)
    return (sc, lr, gb)

def head_logp(model, X):
    sc, lr, gb = model
    a = sc.transform(X)
    return np.log(np.clip(0.55 * lr.predict_proba(a) + 0.45 * gb.predict_proba(a), 1e-08, 1))

def m3(ll, labels):
    g53, gf, fab = (labels.index('glm-5.3'), labels.index('glm-5.3-flash'), labels.index('claude-fable-5'))
    p = np.exp(ll)
    po = np.clip(1 - p[:, g53] - p[:, gf], 1e-08, 1)
    pr = np.log(1 / 16)
    return np.stack([ll[:, g53] - (np.log(po) + pr), ll[:, gf] - (np.log(po) + pr), ll[:, fab]], 1)
KNAMES = [f'kimi:{k}' for k in F54 + X13] + [f'glm53:{k}' for k in F54 + X13] + [f'd:{k}' for k in DIFF]

def kimi_features(sk, sg, n_chars, max_tokens=512):
    sk, sg = (np.asarray(sk, np.float64)[:max_tokens], np.asarray(sg, np.float64)[:max_tokens])
    a, b = (one(sk, n_chars), one(sg, n_chars))
    ea, eb = (single_extra(sk), single_extra(sg))
    return np.array([a[q] for q in F54] + [ea[q] for q in X13] + [b[q] for q in F54] + [eb[q] for q in X13] + [a[q] - b[q] for q in DIFF], dtype=np.float64)

def kimi_logodds(model, X, kind, kim):
    lp = head_logp(model, X)
    if kind == 'bin':
        return lp[:, 1] - lp[:, 0]
    j = list(model[1].classes_).index(kim)
    return lp[:, j] - np.log(np.clip(1 - np.exp(lp[:, j]), 1e-08, 1))
