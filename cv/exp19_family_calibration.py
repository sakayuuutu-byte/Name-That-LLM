"""exp19: does kozykappa's "Matched Family Calibration" (public 0.741 = V27 + MIX_FROM 6 + sibling_variant.py) hold up off the board?
Replays the final ATLAS pair vote on train, cross-fitted by prompt fold (the notebook fits on all train and applies to test):
  base -> + ATLAS duel (V27: weight 0.40) -> + sibling_variant (Claude votes x0.20 on close same-family pairs; Gemini
  prompt-paired shrunk-LDA contrast), accepted only if it changes <= 1 % of rows, as in the notebook.
Bases: tbn12321's stack OOF (the "final stack" kirilltym used in his replay) and our local stack (+GLM +0.2 late 27B).
ATLAS out-of-fold likelihoods: harshitakumari256/ntl-atlas-bundle oof_all.parquet. Token counts: Qwen3 tokenizer (+EOS, cap 384).
    python cv/exp19_family_calibration.py STACK_OOF.npz ATLAS_OOF.parquet QWEN_TOKENIZER.json RULES_DIR
"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, 'cv')
from oofkit import *
from tokenizers import Tokenizer
stack_npz, atlas_pq, tok_json, rules_dir = sys.argv[1:5]
sys.path.insert(0, rules_dir)
import atlas_rules as rules, sibling_variant as sv
tr, labels, y, lps, pb = load()
z = np.load(stack_npz, allow_pickle=False)
assert list(z['labels']) == labels and list(z['ids']) == tr.id.tolist()
fold = z['folds']; F = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
at = pd.read_parquet(atlas_pq).set_index('id').loc[tr.id]
LL = at[['LL_' + l for l in labels]].to_numpy(float)
tok = Tokenizer.from_file(tok_json)
n_tok = np.array([min(len(e.ids) + 1, 384) for e in tok.encode_batch(tr.text.tolist(), add_special_tokens=False)])
S = sum(lps[f'{m}__stage1_on_train'] for m in MEMBERS)
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
ours = log_softmax(log_softmax(stack_oof(np.hstack([S, pb['chatc'][cols].values.astype(float)]), y, F)) + 0.2 * log_softmax(lps['q38r4__oof']))
skip = np.array([l.startswith(('glm-', 'gpt-')) or l == 'kimi-k3' for l in labels])


CAP = 0.01


def replay(L, variant, idx):
    """predictions for rows idx (one held-out fold) after the pair vote; calibration fit on the other folds"""
    trn = np.setdiff1d(np.arange(len(y)), idx)
    mom = rules.fit_pairs(LL[trn], y[trn], n_tok[trn])
    lg = L[idx]; pred = lg.argmax(1)
    pairs = np.argsort(-lg, 1, kind='stable')[:, :2]; a, b = pairs.T
    gap = lg[np.arange(len(idx)), a] - lg[np.arange(len(idx)), b]
    use = np.flatnonzero(~skip[a] & ~skip[b] & (gap < rules.MAX_GAP))
    if variant == 'base' or not len(use):
        return pred
    pr, gp, nt = pairs[use], gap[use], n_tok[idx][use]
    vals = LL[idx][use][np.arange(len(use))[:, None], pr]
    delta = rules.compare(mom, pr, nt, vals)
    old = rules.WEIGHT * delta > gp
    choice = old
    if variant == 'family':
        new = sv.choose(tr.iloc[trn].reset_index(drop=True), LL[trn], y[trn], n_tok[trn], np.asarray(labels), pr, gp, nt, vals, delta)
        if CAP is None or 0 < (new != old).sum() <= CAP * len(idx):  # notebook: <= len(test) // 100
            choice = new
    out = pred.copy(); out[use] = pr[np.arange(len(use)), choice.astype(int)]
    return out


def run(name, L):
    res = {}
    for v in ('base', 'duel', 'family'):
        p = np.zeros(len(y), int)
        for _, b in F:
            p[b] = replay(L, v, b)
        res[v] = p
    print(f'{name}: base {BA(y, res["base"]):.4f}  +ATLAS duel {BA(y, res["duel"]):.4f}  +family calibration {BA(y, res["family"]):.4f}  '
          f'(rows changed by the calibration {(res["family"] != res["duel"]).sum()})')
    fam = {l: [i for i, m in enumerate(labels) if m.startswith(l)] for l in ('gemini', 'claude')}
    for f, ix in fam.items():
        m = np.isin(y, ix)
        print(f'   {f} recall  duel {np.mean(res["duel"][m] == y[m]):.4f}  family {np.mean(res["family"][m] == y[m]):.4f}')
    for v in ('duel', 'family'):
        r = robust_eval(tr, y, lambda idx, v=v: res[v][idx], draws=20); r0 = robust_eval(tr, y, lambda idx: res['duel' if v == 'family' else 'base'][idx], draws=20)
        print(f'   {v} vs previous step: ' + '  '.join(f'm{m}/a{al}:{r[(m, al)] - r0[(m, al)]:+.4f}' for (m, al) in r))


for CAP in (0.01, None):
    print(f'--- acceptance cap: {CAP}')
    run('tbn stack', log_softmax(z['lp'].astype(np.float64)))
    run('our stack', ours)
