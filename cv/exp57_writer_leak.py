"""exp57: is the writer's gain on fresh inflated by training-data overlap?

kirderf's generations also sit in crtproduction's Open Pool; a class-tagged LoRA trained on the pool may have seen them.
Split the fresh rows by whether their text (whitespace-normalised, first 200 chars) is in the pool, then compare
the writer's gain (public settings) and writer-alone accuracy on each part.

    python cv/exp57_writer_leak.py META.npz OUT_DIR FRESH_TEST.csv POOL.parquet
"""
import re
import sys

import numpy as np
import pandas as pd

sys.argv, argv = sys.argv[:3], sys.argv
exec(open(__file__.replace("exp57_writer_leak.py", "exp51_writer_fresh.py")).read().split("pub = decide")[0])
key = lambda s: re.sub(r"\s+", " ", str(s)).strip()[:200]
txt = pd.read_csv(argv[3]).set_index("id").text.reindex(meta["ids"].astype(str))
pool = pd.read_parquet(argv[4], columns=["text", "model", "source_dataset"])
pool["k"] = pool.text.map(key)
pk = pool.drop_duplicates("k").set_index("k")
k = txt.map(key).values
inp = np.isin(k, pk.index)
print(f"fresh rows in the pool: {inp.sum()} of {n}  (kirderf {inp[sets == 'kirderf'].sum()}/{(sets == 'kirderf').sum()},"
      f" coltondowning {inp[sets == 'coltondowning'].sum()}/{(sets == 'coltondowning').sum()})")
hit = pk.reindex(k[inp])
print("pool label agrees with fresh label:", float((hit.model.values == np.array(tags)[yt[inp]]).mean()))
print("pool sources of the hits:", hit.source_dataset.value_counts().head(5).to_dict())

pub = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
wa = np.where(read, np.where(np.isfinite(S), S, -1e18).argmax(1), y_cur)
base_alone = L.argmax(1)
for name, m in [("in pool", inp), ("not in pool", ~inp), ("kirderf not in pool", ~inp & (sets == "kirderf")),
                ("coltondowning", sets == "coltondowning")]:
    rows = np.flatnonzero(m)
    cls = [c for c in classes if (yt[rows] == c).sum() >= 5]
    f = lambda p: float(np.mean([(p[rows][yt[rows] == c] == c).mean() for c in cls]))
    acc = lambda p: float((p[rows] == yt[rows]).mean())
    g = []
    r = np.random.default_rng(0)
    for _ in range(1000):
        ix = rows[r.integers(0, len(rows), len(rows))]
        g.append((pub[ix] == yt[ix]).mean() - (y_cur[ix] == yt[ix]).mean())
    print(f"{name:22s} n={len(rows):4d} classes>=5: {len(cls):2d} | BA 0.780 {f(y_cur):.3f} -> writer {f(pub):.3f} "
          f"({f(pub) - f(y_cur):+.3f}) | acc gain {acc(pub) - acc(y_cur):+.3f} [{np.percentile(g, 5):+.3f}, {np.percentile(g, 95):+.3f}]"
          f" | writer-alone acc {acc(wa):.3f}, base-table-alone acc {acc(base_alone):.3f}")
