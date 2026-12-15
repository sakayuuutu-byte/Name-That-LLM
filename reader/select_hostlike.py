"""Idea 2 for the 8B reader: pick, per class, the pool rows that look most like the host's passages.

The discriminator (char TF-IDF LR, host vs pool) is trained on host train HALF A only (split by prompt, fixed seed);
the reader is then judged on HALF B, which neither the selection nor the reader has seen. Pool rows are scored
out-of-fold (2 folds), as in cv/exp25_host_likeness.py. The reader's own filters are applied first, plus the Kimi
reasoning-high rule (exp21/exp23).

    python reader/select_hostlike.py POOL.parquet train.csv OUT_DIR [per_class]
writes OUT_DIR/ntl_hostlike_pool.parquet (pool columns the reader needs + host_score) and OUT_DIR/host_halves.csv
"""
import sys, os, time
import numpy as np, pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

POOL, TRAIN, OUT = sys.argv[1:4]
PER = int(sys.argv[4]) if len(sys.argv) > 4 else 3500
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
train = pd.read_csv(TRAIN)
LABELS = sorted(train.model.unique())
keep_cols = ["id", "text", "model", "source_dataset", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen",
             "flag_kb_proxy_after_ruling", "max_sim_train_prompt", "max_cos_train"]
pool = pd.read_parquet(POOL, columns=keep_cols)
keep = pool.model.isin(LABELS) & pool.text.notna()
for f in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"):
    keep &= ~pool[f].fillna(False).astype(bool)
keep &= (pool.max_sim_train_prompt.fillna(0) < 0.20) & (pool.max_cos_train.fillna(0) < 0.90) & ~pool.text.isin(set(train.text))
keep &= ~((pool.model == "kimi-k3") & (pool.gen_reasoning != "high"))
pool = pool[keep].reset_index(drop=True)
print(f"pool after filters + Kimi rule: {len(pool)}", flush=True)

rng = np.random.default_rng(0)
prompts = np.sort(train.prompt_id.unique()); rng.shuffle(prompts)
half_a = set(prompts[: len(prompts) // 2])
train["half"] = np.where(train.prompt_id.isin(half_a), "A", "B")
train[["id", "prompt_id", "half"]].to_csv(os.path.join(OUT, "host_halves.csv"), index=False)
host = train[train.half == "A"]

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200000, sublinear_tf=True)
vec.fit(pd.concat([pool.text.sample(30000, random_state=0), host.text]))
Xh = vec.transform(host.text)
Xp = vec.transform(pool.text)
print(f"vectorised ({time.time() - t0:.0f}s)", flush=True)
score = np.zeros(len(pool)); pf = rng.random(len(pool)) < 0.5
for k in (True, False):
    tr_idx = np.where(pf == k)[0]; neg = rng.choice(tr_idx, min(len(tr_idx), 40000), replace=False)
    d = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(
        vstack([Xh, Xp[neg]]), np.r_[np.ones(Xh.shape[0]), np.zeros(len(neg))])
    score[pf != k] = d.decision_function(Xp[pf != k])
pool["host_score"] = score
sel = pool.sort_values("host_score", ascending=False).groupby("model").head(PER)
print(sel.model.value_counts().sort_index().to_string())
print("share of each class's pool kept:", (sel.model.value_counts() / pool.model.value_counts()).round(3).sort_index().to_dict())
sel[["id", "text", "model", "source_dataset", "gen_reasoning", "host_score"]].reset_index(drop=True).to_parquet(
    os.path.join(OUT, "ntl_hostlike_pool.parquet"), index=False)
print(f"wrote {len(sel)} rows ({time.time() - t0:.0f}s)")
