"""exp39: do extra passages written on the host's (reconstructed) prompts make a one-label specialist better?

Prompt-held-out CV on train.csv (GroupKFold by prompt_id, 5 folds x 3 shuffles).
For label L, a binary reader "L vs rest" (char 2-5 TF-IDF + LR) is fit on the training-fold rows of train.csv,
  A: train only
  B: train + extra passages of label L whose prompt_id is in the training folds (no prompt of the held-out fold leaks)
and scored on the held-out fold. Reports AUC(L vs all) and AUC(L vs its confusers) for A and B and the paired gap.
    python cv/exp39_extra_passages_cv.py EXTRA.csv [EXTRA2.csv ...]      (columns: prompt_id, model, text)
"""
import sys, os, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
tr = pd.read_csv(os.path.join(HERE, "..", "train.csv"))
ALLOW_NEW = "--allow-new" in sys.argv   # also use extra passages on prompts that are not train prompts (always in B)
ex = pd.concat([pd.read_csv(f) for f in sys.argv[1:] if not f.startswith("--")], ignore_index=True)
ex = ex[ex.text.astype(str).str.split().str.len() >= 20]
ex["prompt_id"] = ex.prompt_id.astype(str).str.lstrip("R")
CONF = {"kimi-k3": ["gemini-3.8-flash", "glm-5.3", "qwen3.8-max", "gemini-3.6-flash"],
        "qwen3.8-max": ["kimi-k3", "glm-5.3", "gpt-5.5", "claude-sonnet-5"],
        "claude-fable-5": ["glm-5.3", "glm-5.3-flash", "claude-opus-5", "claude-sonnet-5", "claude-opus-4-8"],
        "gemini-3.8-flash": ["gemini-3.7-flash", "gemini-3.6-flash"],
        "gemini-3.7-flash": ["gemini-3.8-flash", "gemini-3.6-flash"]}
prompts = tr.prompt_id.unique()


def fit_score(Xtr_txt, ytr, Xte_txt):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000)
    Xa = v.fit_transform(Xtr_txt); Xb = v.transform(Xte_txt)
    m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(Xa, ytr)
    return m.decision_function(Xb)


rows = []
for L in sorted(set(ex.model) & set(CONF)):
    e = ex[ex.model == L]
    for seed in range(3):
        rng = np.random.RandomState(seed); perm = rng.permutation(prompts); folds = np.array_split(perm, 5)
        for k, held in enumerate(folds):
            te = tr[tr.prompt_id.isin(held)]; tn = tr[~tr.prompt_id.isin(held)]
            ee = e[~e.prompt_id.isin(held) & (e.prompt_id.isin(tn.prompt_id) | (ALLOW_NEW & ~e.prompt_id.isin(prompts)))]
            y = (te.model == L).values; cm = te.model.isin([L] + CONF[L]).values
            for arm, txt, lab in [("A", tn.text, tn.model == L),
                                  ("B", pd.concat([tn.text, ee.text]), np.r_[(tn.model == L).values, np.ones(len(ee), bool)])]:
                s = fit_score(txt.astype(str), np.asarray(lab), te.text.astype(str))
                rows.append(dict(label=L, seed=seed, fold=k, arm=arm, n_extra=len(ee) if arm == "B" else 0,
                                 auc_all=roc_auc_score(y, s), auc_conf=roc_auc_score(y[cm], s[cm])))
    r = pd.DataFrame([x for x in rows if x["label"] == L])
    p = r.pivot_table(index=["seed", "fold"], columns="arm", values=["auc_all", "auc_conf"])
    for met in ["auc_all", "auc_conf"]:
        d = p[met]["B"] - p[met]["A"]
        print(f"{L:18s} {met:9s} A {p[met]['A'].mean():.4f}  B {p[met]['B'].mean():.4f}  gap {d.mean():+.4f} "
              f"(sd over 15 splits {d.std():.4f}, splits B>A {int((d > 0).sum())}/15)  extra/fold ~{r[r.arm=='B'].n_extra.mean():.0f}",
              flush=True)
