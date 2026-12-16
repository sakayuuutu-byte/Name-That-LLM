"""Build robust-v27 + our plan-B reader (notebooks/robust-v27-planb.ipynb).

SUPERSEDED by notebooks/make_allin.py (2026-12-16). Do not push this one: the infer_reader.py in the dataset
sakayuya/ntl-reader-planb saves the ids as an object array, which the loader here opens with allow_pickle=False,
so the reader would be skipped silently. make_allin.py writes a fixed reader script from the notebook itself.

Our own reader (reader/train_reader.py, plan B: question suffix + last-token state; Kaggle run sakayuya/ntl-reader-stage1-planb,
alone on train 0.555, never saw train.csv) scores the test rows before the base ensemble, on both T4s (~10 min).
Its log-probs are added to the base blend's mean log-prob with weight PLANB_W:

    lpn = mean_k(w_k * lp_k)  ->  lpn + PLANB_W * lp_planB

It is added after the division by the member count, so the existing members keep their exact scale.
Every later stage (GSQ 27B, native q8, GLM, Kimi, ATLAS) works on the result as before.

Weight evidence (cv/exp22, our local stack + GLM, the closest local proxy of this base):
nested +0.0037, picks 0.15-0.2 in all five folds; robust (even / uneven mixes, 18 or 3 per prompt) +0.003..+0.008 at 0.1-0.2.
PLANB_W 0.15 = lower end of the picks. On tbn12321's stronger stack the same reader added nothing.

If the reader fails or is late, the notebook goes on without it (identical to robust-v27) and says so in the log.

    python notebooks/make_planb.py
Inputs to add when pushing: dataset sakayuya/ntl-reader-planb (reader_trainable.safetensors, infer_reader.py).
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "robust-v27-evgen.ipynb"
DST = ROOT / "notebooks" / "robust-v27-planb.ipynb"
PLANB_W = 0.15

EDITS = [  # (cell index, old text, new text): each old text must occur exactly once in that cell
    (21, "CLM_W = 0.60\n", f"CLM_W = 0.60\nPLANB_W = {PLANB_W}  # our plan-B reader, added to the base blend (notebooks/make_planb.py)\n"),
    (45, 'p.add_argument("--sk_div", type=int, default=1)\n',
         'p.add_argument("--sk_div", type=int, default=1)\n'
         'p.add_argument("--extra_lp", default="")  # our plan-B reader: npz with ids, lp, labels\n'
         'p.add_argument("--extra_w", type=float, default=0.0)\n'),
    (45, "    lpn = total / max(1, active) if a.sk_div else total\n",
         "    lpn = total / max(1, active) if a.sk_div else total\n"
         "    if EXTRA is not None:\n"
         "        lpn = lpn + a.extra_w * EXTRA\n"),
    (45, "def blend(terms):\n",
         "EXTRA = None\n"
         "if a.extra_lp and a.extra_w > 0:\n"
         "    try:\n"
         "        _z = np.load(a.extra_lp, allow_pickle=False)\n"
         "        _lab = _z['labels'].astype(str).tolist()\n"
         "        assert sorted(_lab) == sorted(LABELS) and _z['ids'].astype(str).tolist() == test.id.astype(str).tolist()\n"
         "        EXTRA = _z['lp'][:, [_lab.index(l) for l in LABELS]].astype(np.float64)\n"
         "        assert EXTRA.shape == (len(test), 18) and np.isfinite(EXTRA).all()\n"
         "        log(f'plan-B reader added to the base blend at weight {a.extra_w}')\n"
         "    except Exception as _e:\n"
         "        EXTRA = None\n"
         "        log('PLAN-B READER SKIPPED:', repr(_e))\n"
         "\n\n"
         "def blend(terms):\n"),
    (47, '        "--out",\n        OUT,\n',
         '        "--out",\n        OUT,\n        "--extra_lp",\n        PLANB_LP,\n        "--extra_w",\n        str(PLANB_W),\n'),
]

NEW_CELL = '''if not FAST_COMMIT:
    # Our plan-B reader on the test rows (both T4s, before the base ensemble). On any failure the run goes on without it.
    PLANB_LP = "/kaggle/temp/planb_lp.npz"
    _w = glob.glob("/kaggle/input/**/ntl-reader-planb/**/reader_trainable.safetensors", recursive=True) or \\
         glob.glob("/kaggle/input/**/reader_trainable.safetensors", recursive=True)
    if _w and PLANB_W > 0:
        _dir = os.path.dirname(_w[0])
        _t = time.time()
        _code = run([sys.executable, "-u", os.path.join(_dir, "infer_reader.py"), "--model_dir", B8, "--weights", _w[0],
                     "--csv", str(TEST_CSV), "--labels_from", os.path.join(DATA, "train.csv"), "--out", PLANB_LP, "--gpus", "2"])
        print(f"plan-B reader exit {_code} in {time.time() - _t:.0f}s", flush=True)
        if _code != 0 and os.path.exists(PLANB_LP):
            os.remove(PLANB_LP)
    else:
        print("PLAN-B READER NOT FOUND: running without it", flush=True)
    import gc as _gc, torch as _torch
    _gc.collect()
    if _torch.cuda.is_available():
        _torch.cuda.empty_cache()
'''

NOTE = f"""> **Plan-B reader added** (notebooks/make_planb.py). Our own Qwen3-8B-Base reader (24 layers, LoRA, question suffix + last-token state;
> trained on the Open Pool only, alone on train 0.555) scores the test rows first. Its log-probs join the base blend at weight {PLANB_W}
> (after the member average, so the other members keep their scale). If it fails, the run continues exactly as robust-v27.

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
