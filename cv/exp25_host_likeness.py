"""exp25 (idea 2): weight the pool row by row by how much it looks like the host's passages ("adversarial validation").

Cross-fitted to avoid leakage: host train is split by prompt into halves A/B. A discriminator (char TF-IDF LR,
host-half-A vs pool) scores every pool row; the 18-class TF-IDF model is trained on a pool sample chosen with that
score and evaluated on host half B (and the mirror). The discriminator never sees the rows it is scored on.

Selections per class (N rows each): random (= stage 0), the N most host-like, the N least host-like (sanity check),
and a softer "drop the 30% least host-like, then random". Each also with the Kimi reasoning-high rule.

    python cv/exp25_host_likeness.py POOL.parquet train.csv [N] [SEED]   (the seed also redraws the prompt halves)
"""
import sys, time
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score

POOL, TRAIN = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
train = pd.read_csv(TRAIN)
LABELS = sorted(train.model.unique())
pool = pd.read_parquet(POOL, columns=["text", "model", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen",
                                      "flag_kb_proxy_after_ruling", "max_sim_train_prompt", "max_cos_train"])
keep = pool.model.isin(LABELS) & pool.text.notna()
for f in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"):
    keep &= ~pool[f].fillna(False).astype(bool)
keep &= (pool.max_sim_train_prompt.fillna(0) < 0.20) & (pool.max_cos_train.fillna(0) < 0.90) & ~pool.text.isin(set(train.text))
pool = pool[keep].reset_index(drop=True)
rng = np.random.default_rng(SEED)
# candidate rows: up to 8,000 per class (keeps the discriminator pass cheap)
cand = np.concatenate([rng.permutation(np.where(pool.model == c)[0])[:8000] for c in LABELS])
pool = pool.iloc[cand].reset_index(drop=True)
kimi_off = (pool.model == "kimi-k3") & (pool.gen_reasoning != "high")
print(f"candidate pool {len(pool)} rows", flush=True)

prompts = train.prompt_id.unique(); rng.shuffle(prompts)
half = train.prompt_id.isin(set(prompts[: len(prompts) // 2])).to_numpy()

vd = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200000, sublinear_tf=True)
vd.fit(pd.concat([pool.text.sample(20000, random_state=0), train.text]))
Xp = vd.transform(pool.text)
rows = []
for side in (0, 1):
    host_fit = train[half if side == 0 else ~half]; host_eval = train[~half if side == 0 else half]
    t0 = time.time()
    # discriminator: host half vs pool; out-of-fold scores for the pool rows (2 folds) so a row is not scored by a model that saw it
    score = np.zeros(len(pool)); pf = rng.random(len(pool)) < 0.5
    Xh = vd.transform(host_fit.text)
    for k in (True, False):
        tr_idx = np.where(pf == k)[0]; neg = rng.choice(tr_idx, min(len(tr_idx), 20000), replace=False)
        from scipy.sparse import vstack
        d = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced").fit(vstack([Xh, Xp[neg]]), np.r_[np.ones(Xh.shape[0]), np.zeros(len(neg))])
        score[pf != k] = d.decision_function(Xp[pf != k])
    print(f"side {side}: discriminator done ({time.time() - t0:.0f}s)", flush=True)
    pool["host"] = score
    for kimi in (False, True):
        P = pool[~kimi_off] if kimi else pool
        sels = {}
        for c, g in P.groupby("model"):
            o = g.sort_values("host", ascending=False).index.to_numpy()
            r = rng.permutation(g.index.to_numpy())
            sels.setdefault("random", []).append(r[:N])
            sels.setdefault("most host-like", []).append(o[:N])
            sels.setdefault("least host-like", []).append(o[::-1][:N])
            top70 = o[: max(N, int(len(o) * 0.7))]
            sels.setdefault("drop 30% least, random", []).append(rng.permutation(top70)[:N])
        for name, parts in sels.items():
            s = pool.loc[np.concatenate(parts)]
            vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300000, sublinear_tf=True)
            vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
            Xs = hstack([vc.fit_transform(s.text), vw.fit_transform(s.text)]).tocsr()
            Xe = hstack([vc.transform(host_eval.text), vw.transform(host_eval.text)]).tocsr()
            pred = LinearSVC(C=0.5).fit(Xs, s.model).predict(Xe)
            ba = balanced_accuracy_score(host_eval.model, pred)
            km = (host_eval.model == "kimi-k3").to_numpy()
            rows.append(dict(side=side, kimi_rule=kimi, selection=name, ba=ba, kimi=(pred[km] == "kimi-k3").mean()))
            print(f"side {side} kimi_rule {kimi!s:5s} {name:24s} BA {ba:.4f}  kimi {rows[-1]['kimi']:.3f}", flush=True)

r = pd.DataFrame(rows)
summ = r.groupby(["kimi_rule", "selection"], sort=False)[["ba", "kimi"]].mean()
summ["d_ba_vs_random_no_rule"] = summ.ba - summ.loc[(False, "random"), "ba"]
print("\nmean over the two halves\n" + summ.round(4).to_string())
