"""exp36: ideas A (cross-prompt label propagation) and C (prior direction) on the fresh hold-out, offline.

Inputs (from sakayuya/ntl-diag-fresh-holdout-do-not-select): final-logits-base.npz (log-probs after the base stage,
native q8 and soft Sinkhorn included), fresh_labels.csv (id, model, set), optionally fresh_members.npz.

A  test-time homogeneity: a passage's 18-d log-prob vector is compared with every other passage; the k nearest
   (cosine on centred log-probs) that are not near-duplicates vote. P' = (1-b) P + b * mean_kNN(P).
C  prior direction: scores = log P - a * log(mean P over the test). a > 0 pushes away from the estimated test mix
   (the balanced-accuracy-optimal direction if P carries the test prior); a < 0 is the Sinkhorn direction.

Each setting is chosen on one set (kirderf / coltondowning) and reported on the other, so no number below is fitted
on the set it is reported on. Bootstrap over passages for the 90% interval of the change.

    python cv/exp36_fresh_offline.py FRESH_DIR
"""
import sys
import json
import numpy as np
import pandas as pd

d = sys.argv[1]
z = np.load(f"{d}/final-logits-base.npz", allow_pickle=False)
ids = z["ids"].astype(str)
labels = z["labels"].astype(str).tolist() if "labels" in z else None
key = "logits" if "logits" in z else [k for k in z.files if k not in ("ids", "labels")][0]
L = z[key].astype(np.float64)
lab = pd.read_csv(f"{d}/fresh_labels.csv", dtype={"id": str}).set_index("id").loc[ids]
if labels is None:
    labels = sorted(pd.read_csv(f"{d}/train_labels.csv").model.unique())
y = np.array([labels.index(m) for m in lab["model"]])
sets = lab["set"].values
print("rows", len(y), "sets", dict(zip(*np.unique(sets, return_counts=True))), "logits key", key)


def norm(lp):
    lp = lp - lp.max(1, keepdims=True)
    return lp - np.log(np.exp(lp).sum(1, keepdims=True))


def ba(pred, mask):
    cls = np.unique(y[mask])
    return float(np.mean([(pred[mask & (y == c)] == c).mean() for c in cls]))


def boot(pa, pb, mask, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.where(mask)[0]
    out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        m = np.zeros(len(y), bool)
        cnt = np.bincount(s, minlength=len(y))
        # weighted BA via repetition counts
        cls = np.unique(y[s])
        r = lambda p: np.mean([np.average(p[y == c] == c, weights=cnt[y == c]) for c in cls if cnt[y == c].sum() > 0])
        out.append(r(pb) - r(pa))
    return np.percentile(out, [5, 95])


LP = norm(L)
if "--present-only" in sys.argv:  # the fresh sets lack 6 classes; this removes the penalty for predicting them
    absent = np.setdiff1d(np.arange(len(labels)), np.unique(y))
    L[:, absent] = -1e9
    LP = norm(L)
    print("decision restricted to the", len(labels) - len(absent), "classes present in the fresh sets")
P = np.exp(LP)
base_pred = LP.argmax(1)
SETS = ["kirderf", "coltondowning"]
for s in SETS + ["all"]:
    m = np.ones(len(y), bool) if s == "all" else sets == s
    print(f"base BA {s}: {ba(base_pred, m):.4f}")

# ---- A: kNN label propagation
X = LP - LP.mean(1, keepdims=True)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
S = X @ X.T
np.fill_diagonal(S, -np.inf)
S[S > 0.999] = -np.inf  # near-duplicates (same answer twice) never vote


def prop(k, b, iters=1):
    nn = np.argsort(-S, axis=1)[:, :k]
    Q = P.copy()
    for _ in range(iters):
        Q = (1 - b) * P + b * Q[nn].mean(1)
    return np.log(Q + 1e-15)


def prior(a):
    return LP - a * np.log(P.mean(0) + 1e-12)[None, :]


grid_A = [(k, b, it) for k in (5, 10, 20, 40) for b in (0.1, 0.2, 0.3, 0.5) for it in (1, 3)]
grid_C = [-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5, 0.75, 1.0]
res = {"base": {s: ba(base_pred, sets == s) for s in SETS}}
for name, grid, f in (("A", grid_A, lambda g: prop(*g)), ("C", grid_C, lambda g: prior(g))):
    preds = {g: f(g).argmax(1) for g in grid}
    print(f"\n== {name}: BA by setting (kirderf / coltondowning)")
    for g in grid:
        print(f"  {g}: {ba(preds[g], sets == 'kirderf'):.4f} / {ba(preds[g], sets == 'coltondowning'):.4f}")
    for pick_on, rep_on in ((SETS[0], SETS[1]), (SETS[1], SETS[0])):
        g = max(grid, key=lambda g: ba(preds[g], sets == pick_on))
        mrep = sets == rep_on
        lo, hi = boot(base_pred, preds[g], mrep)
        d_ = ba(preds[g], mrep) - ba(base_pred, mrep)
        print(f"  picked on {pick_on}: {g} -> on {rep_on}: {d_:+.4f} [90% {lo:+.4f}, {hi:+.4f}]")
        res[f"{name}_pick_{pick_on}"] = dict(setting=str(g), report_on=rep_on, delta=d_, ci90=[lo, hi])
json.dump(res, open(f"{d}/exp36_result.json", "w"), indent=1)
