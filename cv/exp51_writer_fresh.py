"""exp51: the 0.796 writer stage on our 1,753 labelled fresh passages (outputs of sakayuya/ntl-diag-writer-fresh-do-not-select).

Start point = our 0.780 final answers (y_cur) and base score table (L), as the 0.796 writer stage would see them.
The writer read every row with its top-8 authors plus the present answer, so smaller settings can be replayed here.
1. Public settings (SHARE 0.6, TAU 0.5, HOLD 1.0, CARE 1.0, SURE 0.97, TOP 6): gain over y_cur, class bootstrap.
2. Grid of settings; nested prompt-grouped 5-fold: pick on 4 folds, score the 5th.

    python cv/exp51_writer_fresh.py META.npz OUT_DIR
"""
import glob
import itertools
import sys

import numpy as np

meta = np.load(sys.argv[1], allow_pickle=True)
tags = list(meta["tags"].astype(str))
L, y_cur, yt, groups, sets = meta["L"], meta["y_cur"], meta["y_true"], meta["groups"], meta["set"].astype(str)
n = len(yt)
S = np.full((n, 18), np.nan)
for f in sorted(glob.glob(f"{sys.argv[2]}/out_?.npz")):
    o = np.load(f)
    S[o["rows"]] = o["s"]
read = np.isfinite(S).sum(1) >= 2
print(f"rows read {read.sum()} of {n}")
own = np.array([t.startswith(("glm", "kimi")) for t in tags])
classes = np.unique(yt)


def lsm(a):
    a = a - a.max(-1, keepdims=True)
    return a - np.log(np.exp(a).sum(-1, keepdims=True))


def decide(share, tau, hold, care, sure, top, idx=None):
    z = L.copy()
    m = np.flatnonzero(z.argmax(1) != y_cur)
    z[m, y_cur[m]] = z[m].max(1) + hold
    z = lsm(z)
    new = y_cur.copy()
    rows = np.arange(n) if idx is None else idx
    for i in rows:
        if not read[i] or np.exp(z[i].max()) >= sure:
            continue
        c = np.array(sorted(set(np.argsort(-z[i], kind="stable")[:top].tolist()) | {int(y_cur[i])}))
        c = c[np.isfinite(S[i, c])]
        if len(c) < 2:
            continue
        a = lsm(tau * S[i, c])
        v = (1 - share) * z[i, c] + share * a - care * ((c != y_cur[i]) & (own[c] | own[y_cur[i]]))
        new[i] = c[v.argmax()]
    return new


def ba(p, m=None):
    m = np.ones(n, bool) if m is None else m
    return float(np.mean([(p[m & (yt == c)] == c).mean() for c in np.unique(yt[m])]))


rng = np.random.default_rng(0)
grp = {c: np.flatnonzero(yt == c) for c in classes}
B = [{c: g[rng.integers(0, len(g), len(g))] for c, g in grp.items()} for _ in range(2000)]


def boot(p1, p0):
    a1, a0 = p1 == yt, p0 == yt
    o = [np.mean([a1[ix].mean() - a0[ix].mean() for ix in b.values()]) for b in B]
    return np.percentile(o, [5, 95])


pub = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
lo, hi = boot(pub, y_cur)
ch = pub != y_cur
print(f"0.780 final {ba(y_cur):.4f} -> public writer settings {ba(pub):.4f}  gain {ba(pub) - ba(y_cur):+.4f} [{lo:+.4f}, {hi:+.4f}]"
      f"  changed {ch.sum()} (right {int((y_cur[ch] == yt[ch]).sum())} -> {int((pub[ch] == yt[ch]).sum())})")
for s in np.unique(sets):
    m = sets == s
    print(f"  {s}: {ba(y_cur, m):.4f} -> {ba(pub, m):.4f}")
print("\nper class recall, 0.780 -> public writer")
for c in classes:
    m = yt == c
    print(f"  {tags[c]:24s} {(y_cur[m] == c).mean():.3f} -> {(pub[m] == c).mean():.3f}  (n {m.sum()})")
# the writer alone, among its candidates (sanity: is the reader any good here?)
wa = np.where(read, np.where(np.isfinite(S), S, -1e18).argmax(1), y_cur)
print(f"\nwriter alone (argmax over its candidates) on read rows: {ba(wa):.4f}")

grid = list(itertools.product([0.3, 0.45, 0.6, 0.75, 0.9], [0.25, 0.5, 1.0], [0.5, 1.0, 2.0], [0.0, 1.0, 2.0],
                              [0.9, 0.97, 1.01], [4, 6, 8]))
print(f"\ngrid {len(grid)} settings")
preds = {g: decide(*g) for g in grid}
scores = {g: ba(p) for g, p in preds.items()}
best = max(scores, key=scores.get)
print(f"best on all rows (optimistic) {best}: {scores[best]:.4f}   public {scores[(0.6, 0.5, 1.0, 1.0, 0.97, 6)]:.4f}")
# nested: prompt-grouped folds
ug = np.unique(groups)
fold_of = dict(zip(ug, np.random.default_rng(1).permutation(len(ug)) % 5))
fold = np.array([fold_of[g] for g in groups])
nest = y_cur.copy()
for f in range(5):
    tr = fold != f
    g = max(grid, key=lambda g: ba(preds[g], tr))
    print(f"  fold {f}: picked {g}")
    nest[~tr] = preds[g][~tr]
lo, hi = boot(nest, pub)
print(f"nested tuned {ba(nest):.4f} vs public settings {ba(pub):.4f}: {ba(nest) - ba(pub):+.4f} [{lo:+.4f}, {hi:+.4f}]")
lo, hi = boot(nest, y_cur)
print(f"nested tuned vs 0.780 final: {ba(nest) - ba(y_cur):+.4f} [{lo:+.4f}, {hi:+.4f}]")
