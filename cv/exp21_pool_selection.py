"""exp21: stage-1 data selection, checked cheaply with a TF-IDF proxy before spending 8 GPU hours per reader.

Same pool filters and balanced sampling as reader/train_reader.py; each variant drops rows with a pandas
expression (the exact string later passed to train_reader.py --exclude). A char+word TF-IDF linear model
is trained on the sample and scored on the host train rows (never in the pool sample), several seeds.

    python cv/exp21_pool_selection.py POOL.parquet train.csv [per_class] [seeds]
"""
import sys, time
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score

POOL, TRAIN = sys.argv[1], sys.argv[2]
PER = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 2

KIMI_HIGH = 'model == "kimi-k3" and gen_reasoning != "high"'
KIMI_HD = 'model == "kimi-k3" and gen_reasoning not in ["high", "default"]'
ABD_FABLE = 'source_dataset == "abdullah1afify/ntl-generations" and model == "claude-fable-5"'
ABD_ALL = 'source_dataset == "abdullah1afify/ntl-generations"'
GEM37 = ('model == "gemini-3.7-flash" and not (gen_route.fillna("").str.contains("vertex") '
         'or source_dataset == "davidpiln/ntl-vertex-gemini-gen")')
OR = lambda *e: " or ".join(f"({x})" for x in e)
import os
BAD = pd.read_csv(os.environ["EXP23_BAD"]) if os.environ.get("EXP23_BAD") else None
def bad_expr(df):
    keys = set(zip(df.model, df.subset))
    return keys
VARIANTS = {
    "base": "",
    "kimi_high": KIMI_HIGH,
    "kimi_high_default": KIMI_HD,
    "drop_abd_fable": ABD_FABLE,
    "drop_abd_all": ABD_ALL,
    "gem37_vertex": GEM37,
    "all3 (kimi_high+abd_fable+gem37)": OR(KIMI_HIGH, ABD_FABLE, GEM37),
    "all3b (kimi_high+abd_all+gem37)": OR(KIMI_HIGH, ABD_ALL, GEM37),
}
if os.environ.get("ONLY"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["ONLY"].split(",")}
if BAD is not None:
    VARIANTS["drop_bad_sources (exp23)"] = "__BAD__"
    VARIANTS["kimi_high+drop_bad_sources"] = "__BAD__KIMI"
WATCH = ["kimi-k3", "claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"]

train = pd.read_csv(TRAIN)
LABELS = sorted(train.model.unique())
pool = pd.read_parquet(POOL)
keep = pool.model.isin(LABELS) & pool.text.notna()
for f in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"):
    keep &= ~pool[f].fillna(False).astype(bool)
keep &= pool.max_sim_train_prompt.fillna(0) < 0.20
keep &= pool.max_cos_train.fillna(0) < 0.90
keep &= ~pool.text.isin(set(train.text))
pool = pool[keep].reset_index(drop=True)
print(f"pool after stage-0 filters: {len(pool)} rows; per_class {PER}; seeds {SEEDS}", flush=True)

rows = []
for name, ex in VARIANTS.items():
    if ex.startswith("__BAD__"):
        sub = pool.source_dataset.fillna("?") + " | " + pool.gen_reasoning.fillna("").replace("", "?")
        drop = pd.Series([(m, s_) in bad_expr(BAD) for m, s_ in zip(pool.model, sub)], index=pool.index)
        if ex.endswith("KIMI"):
            drop |= pool.eval(KIMI_HIGH, engine="python")
        d = pool[~drop]
    else:
        d = pool[~pool.eval(ex, engine="python")] if ex else pool
    avail = d.model.value_counts()
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        s = pd.concat([g.iloc[rng.permutation(len(g))[:PER]] for _, g in d.groupby("model")])
        t0 = time.time()
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300000, sublinear_tf=True)
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
        X = hstack([vc.fit_transform(s.text), vw.fit_transform(s.text)]).tocsr()
        Xt = hstack([vc.transform(train.text), vw.transform(train.text)]).tocsr()
        pred = LinearSVC(C=0.5).fit(X, s.model).predict(Xt)
        ba = balanced_accuracy_score(train.model, pred)
        rec = {m: float(((pred == m) & (train.model == m)).sum() / (train.model == m).sum()) for m in WATCH}
        rows.append(dict(variant=name, seed=seed, ba=ba, **rec,
                         n_kimi=int(min(avail.get("kimi-k3", 0), PER)), n_fable=int(min(avail.get("claude-fable-5", 0), PER)),
                         n_gem37=int(min(avail.get("gemini-3.7-flash", 0), PER))))
        print(f"{name:34s} seed {seed}  BA {ba:.4f}  " + "  ".join(f"{m.split('-')[0][:4]}{m[-5:]} {rec[m]:.3f}" for m in WATCH)
              + f"  ({time.time() - t0:.0f}s)", flush=True)

r = pd.DataFrame(rows)
summ = r.groupby("variant", sort=False).agg(ba=("ba", "mean"), ba_sd=("ba", "std"), **{m: (m, "mean") for m in WATCH},
                                            n_kimi=("n_kimi", "first"), n_fable=("n_fable", "first"), n_gem37=("n_gem37", "first"))
summ.insert(1, "d_ba", summ.ba - summ.loc["base", "ba"])
pd.set_option("display.width", 250)
print("\nmean over seeds (recall columns are per-class recall on host train)")
print(summ.round(4).to_string())
