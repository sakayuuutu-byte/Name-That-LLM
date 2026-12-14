"""exp14 (H2, local part): if a test passage answered a prompt we hold reference answers for (one per model),
would "which reference answer is it most similar to" identify its model?

Uses the Open Pool: prompts (prompt_group) that have a reference panel (answers from many models) and, for some
models, a second independent answer. Query = the second answer; candidates = one answer per model to the same
prompt. Reports 1-NN accuracy (chance = 1/#candidates), also within-family, for several similarity measures.

usage: python cv/exp14_same_prompt_nn.py POOL_PARQUET
"""
import sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

P = pd.read_parquet(sys.argv[1], columns=["text", "model", "lab", "prompt_group", "source_dataset"])
P = P[P.prompt_group.notna() & (P.prompt_group.astype(str) != "")]
P["pg"] = P.prompt_group.astype(str)
k = P.groupby("pg").model.nunique()
keep = k[k >= 12].index
P = P[P.pg.isin(keep)]
dup = P.groupby(["pg", "model"]).size()
dup = dup[dup >= 2].reset_index()[["pg", "model"]]
print(f"prompts with >=12 models: {len(keep)}; (prompt, model) pairs with >=2 answers: {len(dup)}")
rng = np.random.default_rng(0)
dup = dup.sample(min(len(dup), 4000), random_state=0)

vecs = {
    "word1-2": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2),
    "char3-5": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3),
}
sub = P[P.pg.isin(dup.pg.unique())].reset_index(drop=True)
X = {n: v.fit_transform(sub.text) for n, v in vecs.items()}
lab_of = dict(zip(sub.model, sub.lab))

MAXSIM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
res = {n: [] for n in vecs}; fam = {n: [] for n in vecs}; ncand = []; skipped = []; pair_sim = []; qm = []
by_pg = sub.groupby("pg").indices
for pg, m in zip(dup.pg, dup.model):
    idx = by_pg[pg]
    g = sub.iloc[idx]
    own = idx[(g.model == m).values]
    # keep only independent samples: drop near-copies (the pool unions mirrors and re-uploads)
    W = X["word1-2"][own]; S = (W @ W.T).toarray(); np.fill_diagonal(S, 0)
    ok = [(a, b) for a in range(len(own)) for b in range(len(own)) if a != b and S[a, b] < MAXSIM]
    if not ok:
        skipped.append(1); continue
    a, b = ok[rng.integers(len(ok))]; q, ref_own = own[a], own[b]
    pair_sim.append(S[a, b])
    cands = [ref_own]
    for mm, ii in g[g.model != m].groupby("model").indices.items():
        cands.append(idx[rng.choice(ii)])
    cands = np.array(cands)
    ncand.append(len(cands)); qm.append(m)
    for n in vecs:
        s = (X[n][cands] @ X[n][q].T).toarray().ravel()
        best = cands[s.argmax()]
        res[n].append(sub.model[best] == m)
        fam[n].append(lab_of[sub.model[best]] == lab_of[m])
print(f"near-copy filter word-cos < {MAXSIM}: skipped {len(skipped)}; same-model pair word-cos mean {np.mean(pair_sim):.3f}")
print(f"queries {len(qm)}, candidates per query: mean {np.mean(ncand):.1f} (chance {np.mean(1/np.array(ncand)):.3f})")
for n in vecs:
    print(f"  {n:<8} 1-NN model accuracy {np.mean(res[n]):.3f}   family accuracy {np.mean(fam[n]):.3f}")

# per model, word similarity
q_models = np.array(qm)
acc = pd.Series(res["char3-5"], index=q_models).groupby(level=0).agg(["mean", "size"]).round(3)
print(acc.to_string())

# Note: in the Open Pool every prompt_group belongs to exactly one source (66,939 prompts, all single-source), so the
# query and every candidate above already share one generator setup -- the same situation as host train vs host test.
