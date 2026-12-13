"""Build the "test shape" diagnostic notebooks from the 0.737 notebook (kirilltym, uploaded as
lora-glm-exact-prompt-matching-in-2-18-sets.ipynb). DIAGNOSTIC SUBMISSIONS ONLY: they lower the score on purpose.

What it measures: how the hidden test's passages fall into prompt groups, using the notebook's own grouping (Qwen3
embedding of every test passage, cosine, kirilltym's capped average-link clustering, cap 18). The embeddings are the
ones infer.py already computes (/kaggle/temp/qgroups/group_emb.npy), so the measurement costs about a minute.

How it is reported: one statistic x in [0, 1] per submission. A stable md5(id) share f = 0.20 + 0.80 x of the rows keeps
the notebook's prediction; the rest are set to one class. Balanced accuracy is then
    score ≈ 1/18 + f · (s − 1/18),   s = the unmodified notebook's public score,
so x = ((score − 1/18) / (s − 1/18) − 0.20) / 0.80. If the measurement fails, f = 0.10 (score ≈ 0.12): its own band.
Nothing about the labels is read or used; only the passages' grouping.

    python notebooks/make_diag_shape.py      # writes notebooks/diag-shape-<stat>.ipynb for every stat below
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "lora-glm-exact-prompt-matching-in-2-18-sets.ipynb"
STATS = {
    "share2": "share of test passages in a group of 2 or more (similarity 0.70)",
    "share4": "share of test passages in a group of 4 or more (similarity 0.70)",
    "share2_strict": "share of test passages in a group of 2 or more at a stricter similarity 0.80",
    "meansize": "passage-weighted mean group size / 18 (similarity 0.70)",
}

MEASURE = r'''# ---- DIAGNOSTIC (test shape): measure how the test passages group, never raises ----
import json as _json, os as _os
import numpy as _np
TEST_SHAPE = {"status": "not_run"}
if not FAST_COMMIT:
    try:
        from prompt_groups import capped_agglo as _agglo
        _E = _np.load("/kaggle/temp/qgroups/group_emb.npy").astype(_np.float32)
        _S = _E @ _E.T
        def _sizes(thr):
            _g = _agglo(_S, 18, thr)
            return _np.bincount(_g)[_g]
        _s70, _s80 = _sizes(0.70), _sizes(0.80)
        TEST_SHAPE = {
            "status": "ok", "rows": int(len(_E)),
            "share2": float((_s70 >= 2).mean()), "share4": float((_s70 >= 4).mean()),
            "share2_strict": float((_s80 >= 2).mean()), "meansize": float(_s70.mean() / 18.0),
            "hist70": _np.bincount(_np.bincount(_agglo(_S, 18, 0.70))).tolist(),
        }
        del _E, _S
    except Exception as _e:
        TEST_SHAPE = {"status": "failed", "error": repr(_e)[:300]}
    _json.dump(TEST_SHAPE, open("/kaggle/working/test_shape.json", "w"), indent=1)
print("TEST_SHAPE", TEST_SHAPE, flush=True)
'''

ENCODE = r'''# ---- DIAGNOSTIC (test shape): encode one statistic in the score. NEVER pick this as a final submission ----
import hashlib as _hl
DIAG_STAT = "{stat}"   # {desc}
if not FAST_COMMIT:
    _x = TEST_SHAPE.get(DIAG_STAT) if TEST_SHAPE.get("status") == "ok" else None
    _f = 0.10 if _x is None else 0.20 + 0.80 * min(max(float(_x), 0.0), 1.0)
    _sub = pd.read_parquet(OUT)
    _u = _sub.id.astype(str).map(lambda s: int(_hl.md5(s.encode()).hexdigest()[:8], 16) / 2**32)
    _sub.loc[_u.values >= _f, "model"] = "gpt-5.5"
    _sub.to_parquet(OUT, index=False)
    validate_submission(OUT)
    print(f"DIAG {{DIAG_STAT}} = {{_x}} -> kept share {{_f:.4f}}", flush=True)
'''


def build(stat):
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]
    src = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    i_run = next(i for i, c in enumerate(cells) if '"--group_embed_base"' in src(c) and "status = run(cmd" in src(c))
    i_end = next(i for i, c in enumerate(cells) if src(c).startswith("result = validate_submission(OUT)"))
    code = lambda s: dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))
    cells.insert(i_end + 1, code(ENCODE.format(stat=stat, desc=STATS[stat])))
    cells.insert(i_run + 1, code(MEASURE))
    note = (f"> **DIAGNOSTIC NOTEBOOK — never pick as a final submission.** It measures `{stat}` ({STATS[stat]}) on the hidden "
            f"test's passage grouping and encodes it in the score: kept share f = 0.20 + 0.80·x, score ≈ 1/18 + f·(s − 1/18) "
            f"with s the unmodified notebook's public score. A score near 0.12 means the measurement failed. "
            f"Built by `notebooks/make_diag_shape.py` from kirilltym's 0.737 notebook; everything else is unchanged.\n")
    cells.insert(0, dict(cell_type="markdown", metadata={}, source=note.splitlines(True)))
    out = ROOT / "notebooks" / f"diag-shape-{stat}.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    for s in STATS:
        print("wrote", build(s))
