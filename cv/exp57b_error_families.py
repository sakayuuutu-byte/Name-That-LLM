"""exp57b: after the 0.796 writer (public settings) on fresh, how many errors stay inside the true family.

    python cv/exp57b_error_families.py META.npz OUT_DIR
"""
import sys
import numpy as np
sys.argv = sys.argv[:3]
exec(open("cv/exp51_writer_fresh.py").read().split("pub = decide")[0])
pub = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
fam = lambda t: t.split("-")[0]
F = np.array([fam(t) for t in tags])
e = pub != yt
print("errors", e.sum(), "of", n, "| same family", (F[pub[e]] == F[yt[e]]).sum())
S6 = np.where(np.isfinite(S), S, -1e18)
wa = S6.argmax(1)
ok = read & np.isfinite(S[np.arange(n), yt])
print("writer alone errors where truth was scored", (wa[ok] != yt[ok]).sum(), "of", ok.sum(),
      "same family", (F[wa[ok]] == F[yt[ok]])[wa[ok] != yt[ok]].sum())
import collections
print(collections.Counter(f"{tags[a]}<-{tags[b]}" for a, b in zip(pub[e], yt[e])).most_common(12))
