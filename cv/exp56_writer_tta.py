"""exp56: test-time augmentation for the writer on the labelled fresh passages.
Passes: orig (exp51), rev (the same mates in reverse order; rows with >= 2 mates), nomate (no other answers; rows with
>= 1 mate). Scores are averaged per candidate where a pass has them; the public decision rule is unchanged.
Fresh prompt groups have at most 4 passages, so a different *set* of mates (possible on the 6-per-prompt hidden test)
cannot be tested here.

    python cv/exp56_writer_tta.py META.npz OUT_DIR TTA_DIR
"""
import glob
import sys

import numpy as np

exec(open("cv/exp51_writer_fresh.py").read().split("pub = decide")[0])
S0 = S.copy()


def load(prefix):
    X = np.full((n, 18), np.nan)
    for f in sorted(glob.glob(f"{sys.argv[3]}/{prefix}_?.npz")):
        o = np.load(f)
        X[o["rows"]] = o["s"]
    return X


SR, SN = load("plan_rev"), load("plan_nomate")
print(f"rows with rev {int((np.isfinite(SR).sum(1) >= 2).sum())}, with nomate {int((np.isfinite(SN).sum(1) >= 2).sum())}")


def avg(*A):
    st = np.stack(A)
    return np.where(np.isfinite(st).any(0), np.nanmean(st, 0), np.nan)


import warnings
warnings.filterwarnings("ignore")
V = {"orig": S0, "rev": np.where(np.isfinite(SR), SR, S0), "nomate": np.where(np.isfinite(SN), SN, S0),
     "orig+rev": avg(S0, SR), "orig+nomate": avg(S0, SN), "all3": avg(S0, SR, SN)}
has_both = np.isfinite(SR).sum(1) >= 2
d = (SR - S0)[has_both]
print(f"rev - orig on the same rows: mean {np.nanmean(d):+.3f}, sd {np.nanstd(d):.3f} (log-prob units); "
      f"writer-alone answer changes {(np.nanargmax(np.where(np.isfinite(SR), SR, -1e18), 1) != np.nanargmax(np.where(np.isfinite(S0), S0, -1e18), 1))[has_both].sum()} of {has_both.sum()}")
pub0 = None
res = {}
for k, X in V.items():
    S = X  # decide() reads the global S
    p = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
    wa = np.where(np.isfinite(X), X, -1e18).argmax(1)
    res[k] = p
    if pub0 is None:
        pub0 = p
    lo, hi = boot(p, pub0)
    print(f"{k:12s} writer alone {ba(wa):.4f} | with the public rule {ba(p):.4f}  vs orig {ba(p) - ba(pub0):+.4f} [{lo:+.4f}, {hi:+.4f}]")
