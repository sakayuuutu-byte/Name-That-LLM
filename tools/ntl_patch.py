"""Add our three changes to any notebook of the public Bi-Cluster line (0.764 / 0.773 / 0.780 and their forks).

  --guard      wall-clock guard (notebooks/parts/guard_cell.py) after the cell that defines validate_submission
  --no-kimi    skip the final Kimi apply (the run_kimi call); NTL_KIMI stays as it is, so the GLM queue is unchanged
  --lock T     before the visible-sample cell: keep the base answer where the base stage's top probability >= T
               (fresh hold-out: later stages overturned 42 answers above 0.7 and none of them became right)

Each change checks that its anchor occurs exactly once and stops otherwise, so a renamed cell in a new public
version fails loudly here, not on Kaggle.

    python tools/ntl_patch.py IN.ipynb OUT.ipynb --guard --no-kimi --lock 0.7
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_CELL = '''# ours: keep confident base answers (fresh hold-out: later stages never correctly overturned base answers above 0.7)
LOCK_T = {t}
if not FAST_COMMIT:
    try:
        import os as _os
        import numpy as _np
        _lk = validate_submission(OUT)
        _bp = _np.asarray(base_lp, dtype=_np.float64)
        _bp = _np.exp(_bp - _bp.max(1, keepdims=True))
        _bp /= _bp.sum(1, keepdims=True)
        assert _bp.shape == (len(_lk), 18)
        assert _lk.id.astype(str).tolist() == query_df.id.astype(str).tolist()
        _base_lab = _np.asarray(labels)[_bp.argmax(1)]
        _m = (_bp.max(1) >= LOCK_T) & (_lk.model.to_numpy() != _base_lab)
        _lk.loc[_m, "model"] = _base_lab[_m]
        _tmp = OUT + ".lock.tmp"
        _lk.to_parquet(_tmp, index=False)
        validate_submission(_tmp)
        _os.replace(_tmp, OUT)
        print("[lock] restored", int(_m.sum()), "confident base answers", flush=True)
    except Exception as _exc:
        print("[lock] skipped, submission unchanged:", repr(_exc)[:200], flush=True)
'''


def src(c):
    return "".join(c["source"])


def one(cells, pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(src(c))]
    if len(hits) != 1:
        raise SystemExit(f"{what}: expected one cell, found {hits}")
    return hits[0]


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--no-kimi", action="store_true")
    ap.add_argument("--lock", type=float)
    a = ap.parse_args()
    nb = json.loads(Path(a.src).read_text())
    cells = nb["cells"]
    notes = []
    if a.no_kimi:
        i = one(cells, lambda s: "from kimi_apply import run as run_kimi" in s, "Kimi apply")
        s = src(cells[i])
        if s.count("    if USE_KIMI:\n") != 1:
            raise SystemExit("Kimi apply: 'if USE_KIMI:' not found once")
        cells[i]["source"] = s.replace("    if USE_KIMI:\n", "    if USE_KIMI and False:  # ours: Kimi apply off\n")
        notes.append("the final Kimi stage's changes are off")
    if a.lock is not None:
        i = one(cells, lambda s: s.lstrip().startswith("# Verify a real predictions file"), "visible-sample cell")
        for need in ("base_lp =", "query_df =", "labels ="):
            if not any(need in src(c) for c in cells[:i] if c["cell_type"] == "code"):
                raise SystemExit(f"lock: {need!r} is not defined before the visible-sample cell")
        cells.insert(i, code_cell(LOCK_CELL.format(t=a.lock)))
        notes.append(f"base answers with top probability >= {a.lock} are kept")
    if a.guard:
        i = one(cells, lambda s: "def validate_submission" in s, "validate_submission")
        cells.insert(i + 1, code_cell((ROOT / "notebooks" / "parts" / "guard_cell.py").read_text()))
        notes.append("a wall-clock guard ends the run at 505 minutes with the last valid file")
    first = next(c for c in cells if c["cell_type"] == "markdown")
    first["source"] = src(first) + "\n\nChanges of ours (private copy): " + "; ".join(notes) + "."
    Path(a.dst).write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", a.dst, "|", "; ".join(notes))


if __name__ == "__main__":
    main()
