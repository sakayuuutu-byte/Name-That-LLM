"""Build notebooks/robust-764-nokimi.ipynb: robust-764 with the final Kimi stage's changes switched off.

Why (cv/RESULTS.md, fresh diag per stage): on 1,753 fresh labelled passages the Kimi stage moved 35 answers into kimi-k3,
1 of them right and 20 of them right before; reverting those moves gave +0.011 BA (90% [+0.003, +0.020]).
Only the Kimi apply cell is skipped. NTL_KIMI stays "1" so the GLM queue order is the same as in robust-764: the
measured change was "revert the Kimi moves", nothing else. Every other cell is byte for byte robust-764.

    python notebooks/make_robust764_nokimi.py
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
nb = json.loads((here / "robust-764.ipynb").read_text())
src = lambda c: "".join(c["source"])
hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "from kimi_apply import run as run_kimi" in src(c)]
assert len(hits) == 1
s = src(nb["cells"][hits[0]])
assert s.count("    if USE_KIMI:\n") == 1
nb["cells"][hits[0]]["source"] = s.replace("    if USE_KIMI:\n", "    if USE_KIMI and False:  # ours: Kimi apply off\n")
nb["cells"][0]["source"] = src(nb["cells"][0]) + (
    "\n\nSecond change of ours: the final Kimi stage's changes are switched off (a test: on fresh labelled data it "
    "moved more right answers away than it found Kimi answers). Everything else is the same as robust-764.")
(here / "robust-764-nokimi.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote robust-764-nokimi.ipynb, Kimi apply cell", hits[0])
