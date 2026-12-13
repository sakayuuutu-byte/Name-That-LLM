"""Build the robust variant of the 0.734 notebook (second final-submission slot).

Reverts the settings that were chosen on the public LB and keeps the CV-backed parts:
  1. Sinkhorn 0.30 -> 0.0          (local CV: no gain on even mixes, -2..-6 pts on uneven ones)
  2. exact group joint n_exact 5 -> 3 (+0.001 on LB = noise; one-per-group assumption fails on test)
  3. GLM 3-way share 0.50 -> 0.35, tail ramp off (chosen because it "gained at every step on the public board")
Kept: readers, GLM likelihood, PB-115, class-tagged GPT LM (OOF-backed), Sibling Odds / Apex.

    python notebooks/make_robust.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "0-734-glm-ramp-class-tagged-gpt-sibling-lm.ipynb"
DST = ROOT / "notebooks" / "robust-0734-no-lb-tuning.ipynb"

EDITS = [  # (cell index, old text, new text) - each old text must occur exactly once in that cell
    (26, "'--sinkhorn', '0.30'", "'--sinkhorn', '0.0'"),
    (23, "lam_floor=1e-4, n_exact=5, inj=True", "lam_floor=1e-4, n_exact=3, inj=True"),
    (31, "'--hybrid-alpha', '0.50'", "'--hybrid-alpha', '0.35'"),
    (29, "delta += .10*ramp[:, None]*evidence_delta", "delta += 0.0*ramp[:, None]*evidence_delta  # robust: tail ramp off"),
]
NOTE = """# 🛡️ Robust variant (second final submission)

Same notebook with the public-LB-tuned settings reverted (Sinkhorn 0.30 → 0, `n_exact` 5 → 3,
GLM 3-way share 0.50 → 0.35 with the tail ramp off). Everything CV-backed is unchanged.

---

"""

nb = json.loads(SRC.read_text())
cells = nb["cells"]
for i, old, new in EDITS:
    src = "".join(cells[i]["source"])
    n = src.count(old)
    if n != 1:
        sys.exit(f"cell {i}: expected 1 match of {old!r}, found {n}")
    cells[i]["source"] = src.replace(old, new).splitlines(keepends=True)
cells[0]["source"] = (NOTE + "".join(cells[0]["source"])).splitlines(keepends=True)
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST.relative_to(ROOT))
