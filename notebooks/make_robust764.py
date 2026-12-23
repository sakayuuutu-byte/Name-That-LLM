"""Build notebooks/robust-764.ipynb: our copy of the public 0.764 notebook plus a wall-clock guard.

Why: Kaggle model reads vary 4-13x between sessions (discussion 12/22-23); the 0.764 line has no global clock, so a slow
session could pass the 9 h limit and the submission would fail. The guard (notebooks/parts/guard_cell.py), placed right
after the cell that defines OUT and validate_submission:
  * after every cell, saves a copy of a valid submission.parquet (last good);
  * wraps every later cell in try/except: an error stops the run cleanly instead of failing the notebook;
  * at 520 min it stops the stage's worker processes and keeps stopping them, puts the last good file back, and skips
    every remaining cell; with no file yet it writes a quick CPU classifier's answer.
Tested under nbconvert (Kaggle's executor) for: normal run, cell error, time limit inside a worker, a loop of workers,
and no file yet. Nothing else changes: code cells of the source stay byte for byte.

    python notebooks/make_robust764.py
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
nb = json.loads((here / "copy-omer-764.ipynb").read_text())
src = lambda c: "".join(c["source"])
guard = (here / "parts" / "guard_cell.py").read_text()
idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "def validate_submission" in src(c)]
assert len(idx) == 1
nb["cells"].insert(idx[0] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": guard})
nb["cells"][0]["source"] = src(nb["cells"][0]).replace("(private copy)", "(private copy + wall-clock guard)", 1) + (
    "\n\nOne addition of ours: a wall-clock guard cell after the input checks. It keeps the last valid submission after "
    "every cell, turns an error into a clean stop, and ends the run at 520 minutes with that file, so a slow session "
    "cannot make the submission fail.")
(here / "robust-764.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote robust-764.ipynb, guard at cell", idx[0] + 1)
