"""Build robust-v27 + ALL our own readers (notebooks/robust-v27-allin.ipynb): one LB test of the whole "own reader" direction.

Readers (all trained on the Open Pool only; none saw train.csv):
  planB   Qwen3-8B-Base 24 layers, 18 classes   sakayuya/ntl-reader-planb  reader_trainable.safetensors   w ALLIN_W["planb"]
  mistral Mistral-7B-v0.1 24 layers, 18 classes  sakayuya/ntl-reader-extra  mistral_reader.safetensors      w ALLIN_W["mistral"]
  gemini  Qwen3-1.7B-Base 28 layers, 4 classes   sakayuya/ntl-reader-extra  gemini_reader.safetensors       w ALLIN_W["gemini"]
The two 18-class readers are added to the base blend's mean log-prob (as in make_planb.py):
    lpn = mean_k(w_k lp_k) + w_planB lp_planB + w_mistral lp_mistral
The Gemini reader only re-splits the blend's Gemini mass among the four Gemini classes:
    lpn[G] = fam + log_softmax(lpn[G] - fam + w_gemini * S),   fam = logsumexp(lpn[G])
Weights from cv/exp30 (both 18-class readers: best fixed (0.1, 0.1) on our stack) and cv/exp31 (Gemini: 0.3 on our stack).
Readers run before the base ensemble on both T4s, each with a hard time limit; a reader that fails or is late is left out
and the log says so. The reader script is written by the notebook itself (fixed ids dtype), not taken from the dataset.

    python notebooks/make_allin.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "robust-v27-evgen.ipynb"
DST = ROOT / "notebooks" / "robust-v27-allin.ipynb"
ALLIN_W = {"planb": 0.10, "mistral": 0.10, "gemini": 0.30}
READER_LIMIT_S = {"planb": 1200, "mistral": 1200, "gemini": 600}

EDITS = [  # (cell index, old text, new text): each old text must occur exactly once in that cell
    (21, "CLM_W = 0.60\n", f"CLM_W = 0.60\nALLIN_W = {ALLIN_W!r}  # our own readers (notebooks/make_allin.py)\n"),
    (45, 'p.add_argument("--sk_div", type=int, default=1)\n',
         'p.add_argument("--sk_div", type=int, default=1)\n'
         'p.add_argument("--extra_lp", default="")  # our 18-class readers: comma list of npz (ids, lp, labels)\n'
         'p.add_argument("--extra_w", default="")  # comma list of weights, same order\n'
         'p.add_argument("--fam_lp", default="")  # our Gemini-only reader: npz with 4 Gemini labels\n'
         'p.add_argument("--fam_w", type=float, default=0.0)\n'),
    (45, "    lpn = total / max(1, active) if a.sk_div else total\n",
         "    lpn = total / max(1, active) if a.sk_div else total\n"
         "    for _w, _x in EXTRAS:\n"
         "        lpn = lpn + _w * _x\n"
         "    if FAM is not None:\n"
         "        _g = lpn[:, FAM_IDX]\n"
         "        _m = _g.max(1, keepdims=True)\n"
         "        _fam = _m + np.log(np.exp(_g - _m).sum(1, keepdims=True))\n"
         "        _s = _g - _fam + a.fam_w * FAM\n"
         "        _s = _s - _s.max(1, keepdims=True)\n"
         "        _s = _s - np.log(np.exp(_s).sum(1, keepdims=True))\n"
         "        lpn = lpn.copy()\n"
         "        lpn[:, FAM_IDX] = _fam + _s\n"),
    (45, "def blend(terms):\n",
         "def _own_reader(path, want):\n"
         "    _z = np.load(path, allow_pickle=False)\n"
         "    _lab = _z['labels'].astype(str).tolist()\n"
         "    assert _z['ids'].astype(str).tolist() == test.id.astype(str).tolist(), 'ids differ'\n"
         "    assert all(l in LABELS for l in _lab) and len(_lab) == want, _lab\n"
         "    _x = _z['lp'].astype(np.float64)\n"
         "    assert _x.shape == (len(test), want) and np.isfinite(_x).all()\n"
         "    return _x, _lab\n"
         "\n\n"
         "EXTRAS, FAM, FAM_IDX = [], None, None\n"
         "for _p, _w in zip([s for s in a.extra_lp.split(',') if s], [float(s) for s in a.extra_w.split(',') if s]):\n"
         "    try:\n"
         "        _x, _lab = _own_reader(_p, 18)\n"
         "        EXTRAS.append((_w, _x[:, [_lab.index(l) for l in LABELS]]))\n"
         "        log(f'own reader {_p} added to the base blend at weight {_w}')\n"
         "    except Exception as _e:\n"
         "        log(f'OWN READER SKIPPED {_p}:', repr(_e))\n"
         "if a.fam_lp and a.fam_w > 0:\n"
         "    try:\n"
         "        FAM, _lab = _own_reader(a.fam_lp, 4)\n"
         "        assert all(l.startswith('gemini') for l in _lab)\n"
         "        FAM_IDX = [LABELS.index(l) for l in _lab]\n"
         "        FAM = FAM - FAM.mean(1, keepdims=True)\n"
         "        log(f'Gemini reader re-splits the Gemini mass at weight {a.fam_w}')\n"
         "    except Exception as _e:\n"
         "        FAM = None\n"
         "        log('GEMINI READER SKIPPED:', repr(_e))\n"
         "\n\n"
         "def blend(terms):\n"),
    (47, '        "--out",\n        OUT,\n',
         '        "--out",\n        OUT,\n'
         '        "--extra_lp",\n        ",".join(OWN_LP[k] for k in ("planb", "mistral") if os.path.exists(OWN_LP[k])),\n'
         '        "--extra_w",\n        ",".join(str(ALLIN_W[k]) for k in ("planb", "mistral") if os.path.exists(OWN_LP[k])),\n'
         '        "--fam_lp",\n        OWN_LP["gemini"] if os.path.exists(OWN_LP["gemini"]) else "",\n'
         '        "--fam_w",\n        str(ALLIN_W["gemini"]),\n'),
]

READER_SRC = (ROOT / "reader" / "infer_reader.py").read_text()
GEM = "gemini-3.1-pro-preview,gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash"
NEW_CELL = f'''if not FAST_COMMIT:
    # Our own readers on the test rows (both T4s, before the base ensemble). Each has a hard time limit;
    # a reader that fails, is late or is missing is left out and the run goes on (notebooks/make_allin.py).
    Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)
    Path("/kaggle/temp/own_infer_reader.py").write_text({READER_SRC!r})
    OWN_LP = {{k: f"/kaggle/temp/own_{{k}}_lp.npz" for k in ("planb", "mistral", "gemini")}}

    def _first(pattern):
        hits = sorted(glob.glob(pattern, recursive=True))
        return hits[0] if hits else None

    def _model(*parts):
        hits = [os.path.dirname(c) for c in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
                if all(p in c.lower() for p in parts)]
        return hits[0] if hits else None

    try:
        _own = {{
            "planb": (B8, _first("/kaggle/input/**/ntl-reader-planb/**/reader_trainable.safetensors")
                       or _first("/kaggle/input/**/reader_trainable.safetensors"), ["--keep", "24"]),
            "mistral": (_model("/mistral/", "/7b-v0.1-hf/"), _first("/kaggle/input/**/mistral_reader.safetensors"), ["--keep", "24"]),
            "gemini": (_model("/qwen-3/", "/1.7b-base/"), _first("/kaggle/input/**/gemini_reader.safetensors"),
                       ["--keep", "36", "--labels", "{GEM}"]),
        }}
        OWN_REPORT = {{}}
        for _k, (_mdir, _wts, _extra) in _own.items():
            if not (_mdir and _wts and ALLIN_W.get(_k, 0) > 0):
                OWN_REPORT[_k] = f"NOT FOUND (model {{_mdir}}, weights {{_wts}})"
                print(f"OWN READER {{_k}}: {{OWN_REPORT[_k]}}", flush=True)
                continue
            _t = time.time()
            _cmd = [sys.executable, "-u", "/kaggle/temp/own_infer_reader.py", "--model_dir", _mdir, "--weights", _wts,
                    "--csv", str(TEST_CSV), "--labels_from", os.path.join(DATA, "train.csv"), "--out", OWN_LP[_k],
                    "--gpus", "2"] + _extra
            try:
                _code = subprocess.run(_cmd, timeout={READER_LIMIT_S!r}[_k]).returncode
            except subprocess.TimeoutExpired:
                _code = "timeout"
                subprocess.run(["pkill", "-f", "own_infer_reader.py"])
            if _code != 0 and os.path.exists(OWN_LP[_k]):
                os.remove(OWN_LP[_k])
            OWN_REPORT[_k] = f"exit {{_code}} in {{time.time() - _t:.0f}}s"
            print(f"OWN READER {{_k}}: {{OWN_REPORT[_k]}}", flush=True)
    except Exception as _e:  # never let our readers stop the base pipeline
        print("OWN READERS STOPPED:", repr(_e), flush=True)
    import gc as _gc, torch as _torch
    _gc.collect()
    if _torch.cuda.is_available():
        _torch.cuda.empty_cache()
else:
    OWN_LP = {{k: "/nonexistent" for k in ("planb", "mistral", "gemini")}}
'''

NOTE = f"""> **All our own readers added** (notebooks/make_allin.py): plan-B (Qwen3-8B), Mistral-7B plan-B, and the Gemini-only reader
> (Qwen3-1.7B). All were trained on the Open Pool only. Weights {ALLIN_W}. The 18-class readers join the base blend after the
> member average; the Gemini reader only re-splits the Gemini mass. Any reader that fails is left out; the rest runs as robust-v27.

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
cells.insert(47, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": NEW_CELL.splitlines(keepends=True)})
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST.relative_to(ROOT), "cells", len(cells))
