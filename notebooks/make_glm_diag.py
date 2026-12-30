"""Build notebooks/glm-diag-fresh.ipynb: the GLM likelihood stage (V1) alone, on our fresh hold-out, at full coverage.

Why: in the 0.780 fresh diag the GLM stage was the only later stage with a clear gain
(+0.043, 90% interval +0.027..+0.058), but it reads only 40% of the rows at a fixed
strength (hybrid alpha 0.55). This run saves the stage's raw 18-class member scores for
every fresh passage, so coverage, strength and weight can be tuned offline on CPU
(cv/exp38_glm_lever.py).

What it runs: only the V1 cells of fresh-diag-780 (same code, same inputs), on the fresh
test set and base logits saved by our earlier run (notebook output
sakayuya/ntl-diag-fresh-780-do-not-select). The fresh rows are split into 3 parts so each
part fits one streaming pass (184k tokens). Kimi references are off (NTL_KIMI=0).
The base readers are not rerun, so the GPU time is about 2 h instead of about 12 h.

Usage: python notebooks/make_glm_diag.py
"""
import copy
import json
from pathlib import Path

SRC = Path("notebooks/fresh-diag-780.ipynb")
DST = Path("notebooks/glm-diag-fresh.ipynb")


def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def find(cells, start):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(c).startswith(start)]
    assert len(hits) == 1, (start, hits)
    return hits[0]


cells = json.loads(SRC.read_text())["cells"]
nb = json.loads(SRC.read_text())

NOTE = """# NTL DIAG GLM stage on fresh data (diagnostic only, do not select)

Runs only the GLM likelihood stage (V1) of our 0.780 copy, at full coverage, on our fresh
labelled hold-out, and saves the raw member scores (`glm_part*/v1_member.npz`).
It does not make a competition submission. **Never select this notebook for scoring.**
"""

SETUP = '''# glm-diag: fresh test set and base logits from our earlier fresh diag (same ids, same order)
import os, shutil, sys, subprocess, json, time
from pathlib import Path
import numpy as np, pandas as pd

def _one(name):
    hits = [p for p in Path("/kaggle/input").rglob(name) if p.is_file() and "ntl-diag-fresh-780" in str(p)]
    assert len(hits) == 1, (name, hits)
    return hits[0]

_comp = next(r for r in (Path("/kaggle/input/competitions/name-that-llm"), Path("/kaggle/input/name-that-llm")) if (r / "train.csv").is_file())
FRESH = Path("/kaggle/working/fresh_data"); FRESH.mkdir(parents=True, exist_ok=True)
if not (FRESH / "train.csv").exists():
    os.symlink(_comp / "train.csv", FRESH / "train.csv")
shutil.copyfile(_one("test.csv"), FRESH / "test.csv")
shutil.copyfile(_one("fresh_labels.csv"), "/kaggle/working/fresh_labels.csv")
BASE_LOGITS = str(_one("final-logits-base.npz"))
_t = pd.read_csv(FRESH / "test.csv", dtype={"id": str})
with np.load(BASE_LOGITS, allow_pickle=False) as f:
    assert f["ids"].astype(str).tolist() == _t.id.tolist(), "base logits and fresh test differ"
print("fresh rows", len(_t), flush=True)
'''

IMPORTS = '''import os, shutil, sys, subprocess, json, time
import numpy as np, pandas as pd
NB_T0 = time.time() - (time.monotonic() - NOTEBOOK_STARTED)
'''

RUN = '''# glm-diag: V1 at full coverage on 3 parts of the fresh rows; keep the raw member scores
V1_ENV["NTL_KIMI"] = "0"
_t = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
with np.load(BASE_LOGITS, allow_pickle=False) as f:
    _ids, _labels, _logits = f["ids"].astype(str), f["labels"].astype(str), f["logits"]
_parts = np.array_split(np.random.default_rng(0).permutation(len(_t)), 3)
summary = []
for _k, _rows in enumerate(_parts):
    _rows = np.sort(_rows)
    work = Path(f"/kaggle/temp/glm_part{_k}"); work.mkdir(parents=True, exist_ok=True)
    out = Path(f"/kaggle/working/glm_part{_k}"); out.mkdir(parents=True, exist_ok=True)
    _t.iloc[_rows].to_csv(work / "test.csv", index=False)
    np.savez(work / "logits.npz", ids=_ids[_rows], labels=_labels, logits=_logits[_rows])
    cmd = [
        sys.executable, str(V1_DIR / "v1_stage.py"),
        "--test-csv", str(work / "test.csv"),
        "--final-logits", str(work / "logits.npz"),
        "--post-logits", str(out / "post.npz"),
        "--pb115-dir", PB115_DIR,
        "--train-csv", os.path.join(DATA, "train.csv"),
        "--hybrid-alpha", repr(GLM_ALPHA),
        "--max-cover", "1.0",
        "--max-changed", "1.0",
        "--out", str(out / "candidate.parquet"),
        "--report", str(out / "report.json"),
        "--bin", str(V1_BIN),
        "--pipeline", str(V1_DIR / "run_pipeline.py"),
        "--flash-segs", str(V1_FLASH / "*.gguf"),
        "--glm53-segs", str(V1_GLM53 / "*.gguf"),
        "--model", str(V1_DIR / "ll_model.json"),
        "--work", str(work / "v1-work"),
        "--outdir", str(out),
        "--seq-batch", str(V1_SEQ_BATCH),
        "--ubatch-div", str(V1_UBATCH_DIV),
        "--priority-order",
    ]
    if USE_STREAMED_GLM:
        cmd.append("--streamed")
    for _key, _v in V1_COST.items():
        cmd += ["--" + _key.replace("_", "-"), repr(_v)]
    t0 = time.time()
    try:
        subprocess.run(cmd, env=V1_ENV, check=True)
        with np.load(out / "v1_member.npz", allow_pickle=False) as z:
            n = len(z["ids"])
        summary.append(dict(part=_k, rows=len(_rows), read=n, seconds=round(time.time() - t0)))
    except Exception as exc:
        summary.append(dict(part=_k, rows=len(_rows), error=repr(exc)[:300], seconds=round(time.time() - t0)))
    print("GLM part", summary[-1], flush=True)
    Path("/kaggle/working/glm_summary.json").write_text(json.dumps(summary, indent=1))
'''

DUMP_ANCHOR = "    sel_ids = [ids[j] for j in sel]\n"
DUMP = DUMP_ANCHOR + '''    np.savez_compressed(  # glm-diag: raw member scores for offline tuning
        Path(a.outdir) / "v1_member.npz",
        ids=np.asarray(sel_ids, dtype=str),
        sel=np.asarray(sel),
        order=np.asarray(order),
        ll=ll,
        ll_m3=ll_m3_override,
        labels=np.asarray(labels, dtype=str),
    )
'''

out = [md(NOTE), code(SETUP)]
out.append(copy.deepcopy(cells[find(cells, "MIX_FROM = 6")]))
out.append(copy.deepcopy(cells[find(cells, "# Check the model, dataset and notebook files")]))
out.append(code(IMPORTS))
for name in ["segio.py", "features.py", "v1_token_features.py", "run_pipeline.py", "glm_reader.py",
             "stream_author.py", "kimi_plan.py", "paired_reader.py", "v1_stage.py", "ll_model.json"]:
    c = copy.deepcopy(cells[find(cells, f"%%writefile {name}")])
    if name == "v1_stage.py":
        s = src(c)
        assert s.count(DUMP_ANCHOR) == 1
        c["source"] = s.replace(DUMP_ANCHOR, DUMP)
    for k in ("outputs", "execution_count"):
        if k in c:
            c[k] = [] if k == "outputs" else None
    out.append(c)
out.append(copy.deepcopy(cells[find(cells, "if not FAST_COMMIT:\n    from pathlib import Path\n\n    V1_ENABLED")]))
out.append(copy.deepcopy(cells[find(cells, 'if not FAST_COMMIT:\n    import hashlib\n\n    V1_DIR')]))
out.append(code(RUN))
for c in out:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
nb["cells"] = out
DST.write_text(json.dumps(nb, indent=1))
print("wrote", DST, len(out), "cells")
