"""exp58: our second writer (writer2) with the public writer on the fresh hold-out. Gate for plan B (docs/PLAN_B_WRITER_JA.md).

S = (S_c1 + w * S_w2) / (1 + w), then the public decision rule (0.6/0.5/1.0/1.0/0.97/top6).
w = 0 is the 0.796 writer alone. Reports each w, writer2 alone, same-family errors, and a nested prompt-grouped 5-fold pick of w.

    python cv/exp58_writer2_fresh.py META.npz C1_OUT_DIR W2_OUT.npz [W2_OUT2.npz ...]
"""
import sys

import numpy as np

argv = sys.argv
sys.argv = argv[:3]
exec(open(__file__.replace("exp58_writer2_fresh.py", "exp51_writer_fresh.py")).read().split("pub = decide")[0])
S1 = S.copy()
S2 = np.full_like(S1, np.nan)
for f in argv[3:]:
    o = np.load(f)
    S2[o["rows"]] = o["s"]
r2 = np.isfinite(S2).sum(1) >= 2
print(f"writer2 rows {r2.sum()} of {n}")
F = np.array([t.split("-")[0] for t in tags])


def run(w, idx=None):
    global S
    S = S1 if w == 0 else np.where(r2[:, None], (S1 + w * S2) / (1 + w), S1)
    return decide(0.6, 0.5, 1.0, 1.0, 0.97, 6, idx)


def fam_err(p):
    e = p != yt
    return int(e.sum()), int((F[p[e]] == F[yt[e]]).sum())


base = run(0)
print(f"c1 only: BA {ba(base):.4f}  errors/same-family {fam_err(base)}")
m2 = np.where(np.isfinite(S2), S2, -1e18)
ok = r2 & np.isfinite(S2[np.arange(n), yt])
for name, M in [("c1", np.where(np.isfinite(S1), S1, -1e18)), ("writer2", m2)]:
    wa = M.argmax(1)
    print(f"{name:8s} alone among its candidates, rows where the truth was scored ({ok.sum()}): acc {(wa[ok] == yt[ok]).mean():.4f}"
          f"  acc when the family is right {(wa[ok] == yt[ok])[F[wa[ok]] == F[yt[ok]]].mean():.4f}")
S = np.where(r2[:, None], S2, S1)
p = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
lo, hi = boot(p, base)
print(f"writer2 in place of c1: BA {ba(p):.4f}  vs c1 {ba(p) - ba(base):+.4f} [{lo:+.4f}, {hi:+.4f}]  errors {fam_err(p)}")
W = [0.25, 0.5, 1.0, 2.0]
P = {w: run(w) for w in W}
for w in W:
    lo, hi = boot(P[w], base)
    print(f"c1 + {w:4.2f} writer2: BA {ba(P[w]):.4f}  vs c1 {ba(P[w]) - ba(base):+.4f} [{lo:+.4f}, {hi:+.4f}]  errors {fam_err(P[w])}")
# noise control: writer2 replaced by c1 + random noise of the same size as the (row-centred) writer2 - c1 difference.
# A real second writer must beat what plain noise does to the decision rule.
D = S2 - S1
D = D - np.nanmean(D, 1, keepdims=True)
sd = float(np.nanstd(D))
S2_real = S2
ctrl = {w: [] for w in W}
for seed in range(20):
    S2 = S1 + np.random.default_rng(100 + seed).normal(0, sd, S1.shape)
    for w in W:
        ctrl[w].append(ba(run(w)) - ba(base))
S2 = S2_real
for w in W:
    c = np.array(ctrl[w])
    print(f"noise control (sd {sd:.2f}), w {w:4.2f}: gain mean {c.mean():+.4f}, 95th pct {np.percentile(c, 95):+.4f};"
          f" writer2 {ba(P[w]) - ba(base):+.4f}")
# nested: pick w (including 0) on four prompt-grouped folds, apply on the fifth
ug = np.unique(groups)
fold_of = dict(zip(ug, np.random.default_rng(1).permutation(len(ug)) % 5))
fold = np.array([fold_of[g] for g in groups])
P[0] = base
nest, picks = base.copy(), []
for f in range(5):
    tr = fold != f
    wbest = max([0] + W, key=lambda w: ba(P[w], tr))
    picks.append(wbest)
    nest[~tr] = P[wbest][~tr]
lo, hi = boot(nest, base)
print(f"nested pick of w {picks}: BA {ba(nest):.4f}  vs c1 {ba(nest) - ba(base):+.4f} [{lo:+.4f}, {hi:+.4f}]")
