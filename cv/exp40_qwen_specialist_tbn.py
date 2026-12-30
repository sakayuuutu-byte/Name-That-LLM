"""exp40: does a qwen3.8-max specialist (trained with extra host-prompt Qwen passages) raise BA on top of a full stack?

Base: tbn12321's public stack OOF (dataset tbn12321/ntl-stack-oof v2, CC0; OOF 0.797, LB 0.758). Its 5 folds are
prompt-grouped. For each fold k a "qwen vs rest" reader (char_wb 2-5 TF-IDF + LR) is fit on the other folds' train
rows (+ extra Qwen passages whose prompt is not in fold k) and scores fold k. The specialist's centred decision value
is added to the qwen column of the stack's log-probabilities with weight beta:
  arm A: specialist from train only;  arm B: specialist from train + extra passages.
beta is picked on 4 folds and scored on the 5th (nested). Reports BA, qwen recall/precision, and a class bootstrap.
    python cv/exp40_qwen_specialist_tbn.py stack_oof.npz EXTRA.csv [EXTRA2.csv ...]
"""
import sys, os, warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
tr = pd.read_csv(os.path.join(HERE, "..", "train.csv"))
z = np.load(sys.argv[1], allow_pickle=False)
labels = list(z["labels"]); assert list(z["ids"]) == tr.id.tolist()
y = z["y"]; fold = z["folds"]; T = log_softmax(z["lp"].astype(np.float64), 1)
L = "qwen3.8-max"; q = labels.index(L)
ex = pd.concat([pd.read_csv(f) for f in sys.argv[2:]], ignore_index=True)
ex = ex[(ex.model == L) & (ex.text.astype(str).str.split().str.len() >= 20)]
ex["prompt_id"] = ex.prompt_id.astype(str).str.lstrip("R")


def BA(p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def spec(use_extra):
    s = np.zeros(len(tr))
    for k in range(5):
        te = fold == k; tn = ~te
        held = set(tr.prompt_id[te])
        txt = tr.text[tn].astype(str).tolist(); lab = list((tr.model[tn] == L).values)
        if use_extra:
            e = ex[~ex.prompt_id.isin(held)]
            txt += e.text.astype(str).tolist(); lab += [True] * len(e)
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000)
        m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(v.fit_transform(txt), lab)
        d = m.decision_function(v.transform(tr.text[te].astype(str)))
        s[te] = d - np.median(d)
    return s


def add(s, beta):
    out = T.copy(); out[:, q] += beta * s
    return out


BETAS = np.round(np.arange(0, 1.51, 0.05), 2)
base = T.argmax(1)
print(f"stack alone BA {BA(base):.4f}   qwen recall {np.mean(base[y == q] == q):.3f}  "
      f"precision {np.mean(y[base == q] == q):.3f}  (n qwen {np.sum(y == q)})")
res = {}
for arm, use in [("A train-only", False), ("B +extra", True)]:
    s = spec(use)
    nest = np.zeros(len(y), int); picks = []
    for k in range(5):
        a = fold != k
        bb = max(BETAS, key=lambda b: np.mean([np.mean(add(s, b)[a & (y == c)].argmax(1) == c) for c in np.unique(y)]))
        picks.append(float(bb)); nest[fold == k] = add(s, bb)[fold == k].argmax(1)
    curve = "  ".join(f"{b}:{BA(add(s, b).argmax(1)):.4f}" for b in BETAS[::4])
    res[arm] = nest
    print(f"{arm:13s} nested BA {BA(nest):.4f} ({BA(nest) - BA(base):+.4f})  betas {picks}  "
          f"qwen recall {np.mean(nest[y == q] == q):.3f} precision {np.mean(y[nest == q] == q):.3f}\n    in-sample curve {curve}")

rng = np.random.default_rng(0); classes = np.unique(y)
for name, p in [("B vs stack", (res["B +extra"], base)), ("B vs A", (res["B +extra"], res["A train-only"]))]:
    pc = np.array([np.mean(p[0][y == c] == c) - np.mean(p[1][y == c] == c) for c in classes])
    bs = [rng.choice(pc, len(pc)).mean() for _ in range(4000)]
    print(f"{name}: {pc.mean():+.4f}  class bootstrap 90% [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]")
