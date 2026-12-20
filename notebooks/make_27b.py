"""Build notebooks/robust-27b.ipynb: our final-pick copy of the public 27B lineage.

Base: kozykappa/lb-0-754-ntl-adaptive-ensemble-refinement (Apache 2.0; the 0.754 pipeline, e162 27B reader at 2.2,
plus stage deadlines for Kimi / GPT / ATLAS and length-aware 27B batches). See cv/RESULTS.md "full top-40 re-check".
One change of ours (the same fix as zehaozhao/ntl-v52-divfix and kishor1123 V21): rows the 27B reader left unscored
(time limit) get no 27B vote at all, and the blend divides by the number of members that voted on each row.
Nothing else is changed: no weight tuning, no new stages (they risk the 9 h limit).

    python notebooks/make_27b.py BASE_PULL.json   # kernels/pull response of the base
"""
import json, sys
from pathlib import Path

pull = json.load(open(sys.argv[1]))
nb = json.loads(pull["blob"]["source"])
src = lambda c: "".join(c["source"])

PATCHES = [
    ('    log(f"r27 scored {len(ids)} rows in {float(z[\'seconds\']):.0f}s, mean agreement rows={int(z[\'scored\'].sum())}")\n',
     '    ok_r27 = z["scored"].astype(bool)  # robust-27b: unscored rows (time limit) cast no 27B vote\n'
     '    if not ok_r27.all():\n'
     '        lp[~ok_r27] = 0.0\n'
     '    log(f"r27 scored {len(ids)} rows in {float(z[\'seconds\']):.0f}s, scored_rows={int(ok_r27.sum())}/{len(ids)}")\n'),
    ('    active = sum(abs(v).max() > 0 for v in terms.values())\n'
     '    lpn = total / max(1, active) if a.sk_div else total\n',
     '    if a.sk_div:  # robust-27b: count the members that voted on each row\n'
     '        active = sum((np.abs(v).max(axis=1, keepdims=True) > 0).astype(np.float64) for v in terms.values())\n'
     '        lpn = total / np.maximum(1.0, active)\n'
     '    else:\n'
     '        lpn = total\n'),
]
for old, new in PATCHES:
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in src(c)]
    assert len(hits) == 1 and src(hits[0]).count(old) == 1, f"patch site not unique: {old[:60]!r}"
    c = hits[0]; c["source"] = src(c).replace(old, new)
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# NTL robust 27B (private copy)\n\nCopy of kozykappa's Apache-2.0 notebook "
    "[LB 0.754 Adaptive Ensemble Refinement](https://www.kaggle.com/code/kozykappa/lb-0-754-ntl-adaptive-ensemble-refinement) "
    "and its credited sources. One change: rows the 27B reader leaves unscored get no 27B vote, and the blend divides by "
    "the members that voted on each row (as in zehaozhao/ntl-v52-divfix)."})
out = Path(__file__).with_name("robust-27b.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, len(nb["cells"]), "cells")
