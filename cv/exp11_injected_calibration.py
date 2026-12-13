"""exp11: choose the strength of within-group comparison on labelled passages mixed into the test batch (thread #753053).

World: prompts are split into a "hidden test" half and a "probe" half. The hidden test is cut to a structure we pretend not
to know (answers per prompt, uneven model mix). Probe passages (labelled, with out-of-fold log-probs) are mixed into the
test batch, everything is clustered together by content (TF-IDF cosine, kirilltym's capped average-link, cap 18), and
the comparison strength beta is chosen where the probe passages score best. Then the test passages are decided with it.

Comparison operator (fast mean-field form of "each author at most once per group"):
    q_i(c) ∝ p_i(c) · Π_{j in group, j≠i} (1 − q_j(c))^beta,  a few iterations;  beta = 0 is no comparison.
Probe structure: candidates m ∈ {1-2, 3, 6, 18} answers per prompt; the one whose cluster-size histogram matches the
test's is used (the thread's recipe), so nothing about the hidden test is assumed.

Baselines: every fixed beta; oracle = best beta for that world (unknowable). Regret = oracle − method.
    python cv/exp11_injected_calibration.py [--worlds 8] [--thr 0.12]
"""
import argparse, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(Path(__file__).parent))
from oofkit import load, folds, stack_oof, log_softmax, MEMBERS, BA

BETAS = (0.0, 0.25, 0.5, 1.0, 2.0)
TEST_SHAPES = {'1-2 even': (2, None, True), '1-2 uneven': (2, 1.0, True), '3 uneven': (3, 1.0, False),
               '6 even': (6, None, False), '18 uneven': (18, 1.0, False), '18 even': (18, None, False)}
PROBE_M = {'1-2': (2, True), '3': (3, False), '6': (6, False), '18': (18, False)}


def capped_agglo(similarity, cap=18, thr=0.02):
    """kirilltym's prompt_groups.capped_agglo (Apache-2.0), unchanged logic."""
    count = len(similarity); rows = np.arange(count); labels = rows.copy()
    scores = similarity.astype(np.float32, copy=True); np.fill_diagonal(scores, -np.inf)
    sizes = np.ones(count, dtype=np.int32); active = np.ones(count, dtype=bool)
    best_neighbor = scores.argmax(axis=1); best_score = scores[rows, best_neighbor].copy()
    while True:
        left = int(best_score.argmax())
        if not np.isfinite(best_score[left]) or best_score[left] < thr:
            break
        right = int(best_neighbor[left]); merged = sizes[left] + sizes[right]
        scores[left] = (sizes[left] * scores[left] + sizes[right] * scores[right]) / merged
        scores[:, left] = scores[left]; scores[left, left] = -np.inf
        scores[right, :] = -np.inf; scores[:, right] = -np.inf
        active[right] = False; best_score[right] = -np.inf; sizes[left] = merged; labels[labels == right] = left
        needs = (best_neighbor == left) | (best_neighbor == right) | (rows == left)
        for row in np.flatnonzero(active & needs):
            elig = np.where(sizes[row] + sizes <= cap, scores[row], -np.inf)
            best_neighbor[row] = elig.argmax(); best_score[row] = elig[best_neighbor[row]]
        cand = scores[:, left]
        pref = (cand > best_score) | ((cand == best_score) & (left < best_neighbor))
        imp = active & (sizes + merged <= cap) & np.isfinite(cand) & pref
        best_neighbor[imp] = left; best_score[imp] = cand[imp]
    return labels


def compare(p, groups, beta, iters=4):
    if beta == 0:
        return p
    q = p.copy()
    for _ in range(iters):
        new = q.copy()
        for g in groups:
            if len(g) < 2:
                continue
            lo = np.log(np.clip(1 - q[g], 1e-6, 1))
            excl = lo.sum(0, keepdims=True) - lo                     # sum over the other members
            s = np.log(np.clip(p[g], 1e-12, 1)) + beta * excl
            s = np.exp(s - s.max(1, keepdims=True)); new[g] = s / s.sum(1, keepdims=True)
        q = new
    return q


def sample(gidx, y, rng, m, alpha, one_or_two):
    keep = np.ones(18) if alpha is None else rng.dirichlet([alpha] * 18); keep = keep / keep.max()
    out = []
    for v in gidx:
        k = rng.integers(1, 3) if one_or_two else m
        s = rng.choice(v, min(k, len(v)), replace=False)
        out += list(s[rng.random(len(s)) < keep[y[s]]])
    return np.array(out, dtype=int)


def size_hist(labels, idx_mask):
    """share of the given passages that sit in clusters of size 1, 2-3, 4-8, 9+."""
    _, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    sz = cnt[inv][idx_mask]
    return np.array([(sz == 1).mean(), ((sz >= 2) & (sz <= 3)).mean(), ((sz >= 4) & (sz <= 8)).mean(), (sz >= 9).mean()])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--worlds', type=int, default=8); ap.add_argument('--thr', type=float, default=0.12)
    a = ap.parse_args()
    tr, labels, y, lps, _ = load()
    S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
    M = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words='english').fit_transform(tr.text)
    prompts = np.array(sorted(tr.prompt_id.unique())); by_p = tr.groupby('prompt_id').indices
    rows = {k: [] for k in ['fixed', 'adaptive', 'oracle', 'chosen', 'probe_m']}
    table = {}
    for w in range(a.worlds):
        rng = np.random.default_rng(w)
        p = np.exp(log_softmax(stack_oof(S, y, folds(tr, w))))
        perm = rng.permutation(prompts); test_p, probe_p = perm[:75], perm[75:]
        g_test = [by_p[x] for x in test_p]; g_probe = [by_p[x] for x in probe_p]
        for shape, (m, al, ot) in TEST_SHAPES.items():
            T = sample(g_test, y, rng, m, al, ot)
            # 1) cluster the test alone -> its size histogram (what a notebook can see)
            simT = (M[T] @ M[T].T).toarray(); labT = capped_agglo(simT, 18, a.thr)
            hT = size_hist(labT, np.ones(len(T), bool))
            # 2) probes of each candidate structure, clustered together with the test; pick the best histogram match
            best = None
            for pm, (k, ot2) in PROBE_M.items():
                P_ = sample(g_probe, y, rng, k, None, ot2)
                idx = np.concatenate([T, P_]); sim = (M[idx] @ M[idx].T).toarray()
                lab = capped_agglo(sim, 18, a.thr)
                is_probe = np.r_[np.zeros(len(T), bool), np.ones(len(P_), bool)]
                d = np.abs(size_hist(lab, is_probe) - size_hist(lab, ~is_probe)).sum()
                if best is None or d < best[0]:
                    best = (d, pm, idx, lab, is_probe)
            _, pm, idx, lab, is_probe = best
            groups = [np.flatnonzero(lab == c) for c in np.unique(lab)]
            sc_probe, sc_test = {}, {}
            for b in BETAS:
                q = compare(p[idx], groups, b).argmax(1)
                sc_probe[b] = BA(y[idx][is_probe], q[is_probe]); sc_test[b] = BA(y[idx][~is_probe], q[~is_probe])
            bsel = max(BETAS, key=lambda b: (sc_probe[b], -b))
            r = table.setdefault(shape, {'fixed': {b: [] for b in BETAS}, 'adaptive': [], 'oracle': [], 'chosen': [], 'probe_m': []})
            for b in BETAS:
                r['fixed'][b].append(sc_test[b])
            r['adaptive'].append(sc_test[bsel]); r['oracle'].append(max(sc_test.values())); r['chosen'].append(bsel); r['probe_m'].append(pm)
        print(f'world {w} done', flush=True)
    print('\nBA on the hidden-test passages (mean over worlds). beta 0 = no comparison.')
    print(f'{"test shape":11s} | ' + ' '.join(f'b={b:<4}' for b in BETAS) + ' | adaptive | oracle | chosen betas | probe m picked')
    reg = {b: [] for b in BETAS}; reg_a = []
    for shape, r in table.items():
        o = np.array(r['oracle'])
        for b in BETAS:
            reg[b].append(o - np.array(r['fixed'][b]))
        reg_a.append(o - np.array(r['adaptive']))
        print(f'{shape:11s} | ' + ' '.join(f'{np.mean(r["fixed"][b]):.4f}' for b in BETAS) + f' |  {np.mean(r["adaptive"]):.4f}  | {o.mean():.4f} | '
              + ','.join(str(x) for x in r['chosen']) + ' | ' + ','.join(r['probe_m']))
    print('\nregret vs the per-world oracle: mean / worst shape (mean over worlds)')
    for b in BETAS:
        v = np.array([x.mean() for x in reg[b]]); print(f'  fixed beta {b:<4}: {v.mean():.4f} / {v.max():.4f}')
    v = np.array([x.mean() for x in reg_a]); print(f'  adaptive      : {v.mean():.4f} / {v.max():.4f}')


if __name__ == '__main__':
    main()
