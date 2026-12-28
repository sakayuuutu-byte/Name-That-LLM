"""Build notebooks/fresh-diag-764.ipynb: run the 0.764 pipeline (our unchanged copy) on fresh labelled passages.

Diagnostic only, never a submission. The competition test.csv is replaced by passages generated after every public
checkpoint was trained (kirderf/ntl-proxy-gens, days 2026-12-12..21; coltondowning/ntl-passages-non-claude-classes),
sampled 1-4 answers per prompt like the hidden test. Two additions to the pipeline:
  * infer.py dumps every base member's log probabilities and the Bi-Cluster outputs (fresh_members.npz), so blend
    settings (Bi-Cluster share, 27B weight, members) can be compared offline without another GPU run;
  * a last cell scores the base blend and the final submission against the labels (fresh_eval.json).
The five multi-depth readers stay removed (as in 0.764) to keep the run near 3-4 GPU hours.

    python notebooks/make_fresh_diag.py                                   # 0.764 (fresh-diag-764.ipynb)
    python notebooks/make_fresh_diag.py copy-gatewood-780.ipynb fresh-diag-780.ipynb 0.780

The 0.780 build also snapshots submission.parquet after every cell that changes it (stages/NN.parquet), so each
later stage can be scored on its own.
"""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
SRC, DST, TAG = (sys.argv[1:4] if len(sys.argv) > 3 else ("copy-omer-764.ipynb", "fresh-diag-764.ipynb", "0.764"))
nb = json.loads((here / SRC).read_text())
src = lambda c: "".join(c["source"])

BUILD = r'''# fresh-diag: build a labelled test set from passages generated after the public checkpoints
import os, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd

def _find(name):
    hits = [p for p in Path("/kaggle/input").rglob(name) if p.is_file()]
    assert hits, f"{name} not mounted"
    return hits[0]

_comp = next(r for r in (Path("/kaggle/input/competitions/name-that-llm"), Path("/kaggle/input/name-that-llm")) if (r / "train.csv").is_file())
_labels = sorted(pd.read_csv(_comp / "train.csv", usecols=["model"]).model.unique())
_rng = np.random.default_rng(0)

def _sample(df, key, set_name):
    rows = []
    for _, g in df.groupby(key, sort=True):
        g = g.drop_duplicates("model")
        k = int(min(len(g), _rng.integers(1, 5)))
        rows.append(g.sample(k, random_state=int(_rng.integers(1 << 30))))
    out = pd.concat(rows, ignore_index=True)
    out["set"] = set_name
    return out[["text", "model", "set"]]

kg = pd.read_csv(_find("ntl_kgen_all.csv"))
kg["day8"] = kg["day"].astype(str).str.replace(r"\D", "", regex=True).str[:8]
kg = kg[(kg.day8 >= "20261212") & (kg.day8 <= "20261221") & kg.passed_filter.astype(bool) & (kg.finish == "stop")]
kg = kg[kg.text.astype(str).str.len() > 0]
kg["prompt_canon"] = kg["prompt_canon"].fillna(kg["prompt_id"].astype(str))
_cdp = [p for p in Path("/kaggle/input").rglob("passages.csv") if "non-claude" in str(p) and (p.parent / "prompts.csv").is_file()]
assert len(_cdp) == 1, _cdp
cd = pd.read_csv(_cdp[0])
assert {"prompt_id", "model", "text"} <= set(cd.columns)
fresh = pd.concat([_sample(kg, "prompt_canon", "kirderf"), _sample(cd, "prompt_id", "coltondowning")], ignore_index=True)
fresh = fresh[fresh.model.isin(_labels)].sample(frac=1.0, random_state=0).reset_index(drop=True)
fresh["id"] = [hashlib.sha1(f"fresh{i}".encode()).hexdigest()[:12] for i in range(len(fresh))]
FRESH = Path("/kaggle/working/fresh_data"); FRESH.mkdir(parents=True, exist_ok=True)
for f in ("train.csv",):
    if not (FRESH / f).exists():
        os.symlink(_comp / f, FRESH / f)
fresh[["id", "text"]].to_csv(FRESH / "test.csv", index=False)
fresh[["id", "model", "set"]].to_csv("/kaggle/working/fresh_labels.csv", index=False)
print("fresh test rows", len(fresh), fresh.groupby("set").size().to_dict(), "classes", fresh.model.nunique(), flush=True)
'''

EVAL = r'''# fresh-diag: score against the labels
import json
import numpy as np, pandas as pd
lab = pd.read_csv("/kaggle/working/fresh_labels.csv", dtype={"id": str})
def ba(t, p):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))
res = {}
sub = pd.read_parquet("/kaggle/working/submission.parquet").merge(lab, on="id", suffixes=("_pred", ""))
for s in ["kirderf", "coltondowning", "all"]:
    m = (sub.set == s) if s != "all" else np.ones(len(sub), bool)
    res[f"final_{s}"] = dict(n=int(m.sum()), ba=round(ba(sub.model[m].values, sub.model_pred[m].values), 4))
try:
    z = np.load("/kaggle/working/final-logits-base.npz")
    base = pd.DataFrame({"id": z["ids"].astype(str), "pred": z["labels"].astype(str)[z["logits"].argmax(1)]}).merge(lab, on="id")
    for s in ["kirderf", "coltondowning", "all"]:
        m = (base.set == s) if s != "all" else np.ones(len(base), bool)
        res[f"base_{s}"] = dict(n=int(m.sum()), ba=round(ba(base.model[m].values, base.pred[m].values), 4))
except Exception as e:
    res["base_error"] = repr(e)
json.dump(res, open("/kaggle/working/fresh_eval.json", "w"), indent=1)
for k, v in res.items():
    print(k, v, flush=True)
'''

DUMP = (
    'try:  # fresh-diag: dump every member for offline blend checks\n'
    '    _d = {f"lp__{k}": np.asarray(v, np.float32) for k, v in LP.items()}\n'
    '    for _n, _r in BICL.items():\n'
    '        for _f, _v in _r.items():\n'
    '            _d[f"bicl__{_n}__{_f}"] = np.asarray(_v)\n'
    '    np.savez("/kaggle/working/fresh_members.npz", ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS), **_d)\n'
    '    log("fresh dump:", sorted(_d))\n'
    'except Exception as _e:\n'
    '    log("fresh dump failed:", repr(_e))\n'
    'P = bicl_family(bicl_mix(blend(LP)))\n'
)

def patch(old, new):
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in src(c)]
    assert len(hits) == 1 and src(hits[0]).count(old) == 1, old[:60]
    hits[0]["source"] = src(hits[0]).replace(old, new)

patch('            Path("/kaggle/input/competitions/name-that-llm"),\n',
      '            Path("/kaggle/working/fresh_data"),  # fresh-diag\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
patch("P = bicl_family(bicl_mix(blend(LP)))\n", DUMP)
# keep a copy of the base-stage logits for the base-blend score
patch('    base_predictions = validate_submission(OUT)\n',
      '    base_predictions = validate_submission(OUT)\n    import shutil; shutil.copy(FINAL_LOGITS, "/kaggle/working/final-logits-base.npz")  # fresh-diag\n')

STAGES = r'''# fresh-diag: keep a copy of submission.parquet after every cell that changes it
import hashlib as _hl, shutil as _sh
from pathlib import Path as _P
_STG = _P("/kaggle/working/stages"); _STG.mkdir(exist_ok=True)
_stg_last = [None, 0]
def _stg_hook(result=None):
    _stg_last[1] += 1
    try:
        _o = _P("/kaggle/working/submission.parquet")
        if _o.is_file():
            _h = _hl.sha1(_o.read_bytes()).hexdigest()
            if _h != _stg_last[0]:
                _stg_last[0] = _h
                _sh.copy(_o, _STG / f"{_stg_last[1]:03d}.parquet")
                print(f"[stages] snapshot after cell {_stg_last[1]}", flush=True)
    except Exception as _e:
        print("[stages] failed", repr(_e)[:120], flush=True)
get_ipython().events.register("post_run_cell", _stg_hook)
'''
if TAG != "0.764":
    nb["cells"].insert(next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"), {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": STAGES})
first_code = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
nb["cells"].insert(first_code, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": BUILD})
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": EVAL})
nb["cells"][0]["source"] = ("# NTL DIAG fresh hold-out (diagnostic only, do not select)\n\nRuns our unchanged copy of the public " + TAG + " notebook "
    "on fresh labelled passages (kirderf/ntl-proxy-gens, coltondowning/ntl-passages-non-claude-classes) instead of the "
    "competition test, and dumps the base members for offline checks. It writes no valid competition submission.\n\n" + src(nb["cells"][0]))
(here / DST).write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST)
