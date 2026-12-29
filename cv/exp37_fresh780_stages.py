"""exp37: the 0.780 line on the fresh hold-out, stage by stage (outputs of sakayuya/ntl-diag-fresh-780-do-not-select).

Stage snapshots (submission.parquet after each changing cell): 019 base, 032 GLM likelihood, 034 sibling residual +
typography, 038 Kimi, 040 class-tag GPT reader, 047 ATLAS, 049 within-family assignment (= final; Flash gate changed 0).
For each stage: BA before/after, and the effect of undoing only that stage's changes in the final file (class bootstrap).
Then the confidence lock on top of the final file and of final-without-Kimi; threshold picked on one set, shown on the other.

    python cv/exp37_fresh780_stages.py DIR
"""
import sys
import numpy as np
import pandas as pd

d = sys.argv[1]
z = np.load(f"{d}/final-logits-base.npz")
labs = z["labels"].astype(str)
ids = z["ids"].astype(str)
L = z["logits"].astype(np.float64)
P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
lab = pd.read_csv(f"{d}/fresh_labels.csv", dtype={"id": str}).set_index("id").loc[ids]
y = lab.model.values; S = lab.set.values
base = labs[P.argmax(1)]; conf = P.max(1)
st = {n: pd.read_parquet(f"{d}/stages__{n}.parquet").set_index("id").loc[ids].model.values for n in ["019", "032", "034", "038", "040", "047", "049"]}
final = pd.read_parquet(f"{d}/submission.parquet").set_index("id").loc[ids].model.values
assert (st["049"] == final).all()
names = {"032": "GLM", "034": "sibling+typography", "038": "Kimi", "040": "GPT class-tag", "047": "ATLAS", "049": "within-family assign"}
grp = {c: np.where(y == c)[0] for c in np.unique(y)}
rng = np.random.default_rng(0)
B = [{c: g[rng.integers(0, len(g), len(g))] for c, g in grp.items()} for _ in range(2000)]


def ba(p, m=None):
    m = np.ones(len(y), bool) if m is None else m
    return float(np.mean([(p[m & (y == c)] == c).mean() for c in np.unique(y[m])]))


def boot(p1, p0):
    a1, a0 = p1 == y, p0 == y
    o = [np.mean([a1[ix].mean() - a0[ix].mean() for ix in b.values()]) for b in B]
    return np.percentile(o, [5, 95])


print(f"base argmax {ba(base):.4f}  stage019 {ba(st['019']):.4f}  final {ba(final):.4f}")
prev = st["019"]
print("\nstage | changed | right before -> after | BA all (kir / col) | undo only this stage in final [90%]")
for n, nm in names.items():
    cur = st[n]; ch = cur != prev
    undo = final.copy(); undo[ch] = prev[ch]  # put back what this stage replaced, if nothing later moved it
    undo = np.where(ch & (final == cur), prev, final)
    lo, hi = boot(final, undo)
    print(f"{nm:22s} {ch.sum():4d} | {int((prev[ch] == y[ch]).sum()):3d} -> {int((cur[ch] == y[ch]).sum()):3d} | "
          f"{ba(cur):.4f} ({ba(cur, S == 'kirderf'):.4f} / {ba(cur, S == 'coltondowning'):.4f}) | "
          f"keep-stage gain {ba(final) - ba(undo):+.4f} [{lo:+.4f}, {hi:+.4f}]")
    prev = cur

ch = (st["038"] != st["034"]) & (final == st["038"])
nokimi = np.where(ch, st["034"], final)
print(f"\nno-Kimi: {ba(nokimi):.4f} vs final {ba(final):.4f}")
print("\nlock: keep base answer where base conf >= t (on final / on no-Kimi); kir / col / all")
for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    r = []
    for f in (final, nokimi):
        p = np.where(conf >= t, base, f)
        r.append(f"{ba(p, S == 'kirderf'):.4f}/{ba(p, S == 'coltondowning'):.4f}/{ba(p):.4f}")
    print(f"  t {t}: final+lock {r[0]}   nokimi+lock {r[1]}")
p = np.where(conf >= 0.7, base, nokimi)
lo, hi = boot(p, final)
print(f"\nnokimi+lock0.7 vs final: {ba(p) - ba(final):+.4f} [90% {lo:+.4f}, {hi:+.4f}]")
over = (conf >= 0.7) & (final != base)
print("final overturned", int(over.sum()), "base answers with conf >= 0.7; right before", int((base[over] == y[over]).sum()), "right after", int((final[over] == y[over]).sum()))
