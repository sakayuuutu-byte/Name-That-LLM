"""Build the robust + Kimi-K3 variant from the robust notebook.

Changes on top of robust-0734-no-lb-tuning.ipynb:
  1. GLM likelihood coverage 0.40 -> 0.20 (local CV: no loss, all true GLM/fable rows sit in the top 20-40%)
  2. V1 (GLM) deadline 8.8 h -> 7.6 h, to free about an hour
  3. a new last stage: Kimi-K3 INT3 likelihood fusion (siddhantrajhans' d9i recipe, +0.007 LB in the write-up)
     with GLM-5.3 int4 as its reference model. Only moves rows into / out of kimi-k3; fail-safe.

New inputs to attach on Kaggle:
  - Model andy2709/kimi-k3-int3-t4          (all 8 instances, int3-t4-p0 ... p7)
  - Model rameshln/ntl-glm53-int4-store     (all 6 instances, int4-g64-p1 ... p6)
  - Dataset siddhantrajhans/name-that-llm-pipeline-code

    python notebooks/make_kimi.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "robust-0734-no-lb-tuning.ipynb"
DST = ROOT / "notebooks" / "robust-kimi-0734.ipynb"

EDITS = [
    (31, "'--max-cover', '0.40'", "'--max-cover', '0.20'"),
    (28, "V1_DEADLINE_H = 8.8 ", "V1_DEADLINE_H = 7.6 "),
]

KIMI_MD = """## 🦉 Kimi-K3 likelihood fusion (added in the robust + Kimi variant)

kimi-k3 is one of the weakest classes of every public stack (local CV recall 0.55, mostly taken by gpt-5.5 and
claude-fable-5), and Kimi-K3 has open weights. This stage reads the rows whose top 3 holds kimi-k3 with the real model
(INT3, layer-streamed over both T4s) and with GLM-5.3 int4 as a reference, then adds the fitted offset of
siddhantrajhans' d9i entry (`kint3_fusion_d9i_top3_kp69.json`, probe block dropped) to the kimi-k3 column.

- Runs last. Only rows that move into or out of kimi-k3 change; everything else stays byte-identical.
- The base log-probs are temperature-matched to the entropy of the stack the fusion was fitted on (0.95).
- Skips itself when under 25 minutes are left, on any error, or if it would change more than 6 % of the rows.
"""

KIMI_CODE = r'''# ---- Kimi-K3 INT3 likelihood fusion (robust + Kimi variant): last stage, fail-safe ----
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
KIMI_ENABLED = True
KIMI_END_H = 8.75            # everything ends this many hours after the notebook started (the limit is 9 h)
KIMI_MIN_S = 25 * 60         # skip when less time than this is left
KIMI_MAX_CHANGED = 0.06      # keep the submission untouched if the fusion would change more rows than this
KIMI_E_REF = 0.95            # mean entropy of the stack the fusion was fitted on (local CV: 0.93 to 1.04)
KIMI_FUSION = 'kint3_fusion_d9i_top3_kp69.json'
KIMI_WORK = Path('/kaggle/temp/kimi')


def _kimi_assets():
    code = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/ll_member_k3.py', recursive=True)})
    assert code, 'Kimi: attach the dataset siddhantrajhans/name-that-llm-pipeline-code'
    for f in ('kimi_stage.py', 'kimi_reader.py', 'glm_stage.py', 'glm_reader.py', KIMI_FUSION, 'kimi_prefix.txt', 'glm_prefix_ids.txt'):
        assert os.path.exists(os.path.join(code[0], f)), ('Kimi: missing', f)
    shards = {os.path.basename(p) for p in glob.glob('/kaggle/input/**/model-*-of-00094.safetensors', recursive=True)}
    assert len(shards) == 94, f'Kimi: {len(shards)} of 94 INT3 shards attached (model andy2709/kimi-k3-int3-t4, all 8 instances)'
    assert glob.glob('/kaggle/input/**/tiktoken.model', recursive=True), 'Kimi: tiktoken.model not found'
    glm = [p for p in glob.glob('/kaggle/input/**/top.safetensors', recursive=True) if 'glm53-int4' in p
           or os.path.exists(os.path.join(os.path.dirname(p), 'ntl_store_part.json')) or os.path.exists(os.path.join(os.path.dirname(p), 'ntl_store.json'))]
    assert glm, 'Kimi: GLM-5.3 int4 store not attached (model rameshln/ntl-glm53-int4-store, all 6 instances)'
    return code[0]


def _kimi_logits():
    """Post-GLM log-probs (prefix-votes.npz) if the GLM stage applied, else the stack's final logits."""
    for path in ('/kaggle/temp/prefix-votes.npz', FINAL_LOGITS):
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                key = 'logits' if 'logits' in z.files else 'logp' if 'logp' in z.files else z.files[0]
                return path, z[key].astype(np.float64), [str(x) for x in z['labels']] if 'labels' in z.files else None, \
                    [str(x) for x in z['ids']] if 'ids' in z.files else None
    raise FileNotFoundError('no base logits')


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def _kimi_stage():
    rep = {'status': 'started'}
    t_end = NB_T0 + KIMI_END_H * 3600
    left = t_end - time.time()
    rep['left_s'] = round(left)
    if left < KIMI_MIN_S:
        rep['status'] = f'skipped: {left:.0f} s left'
        return rep
    code = _kimi_assets()
    KIMI_WORK.mkdir(parents=True, exist_ok=True)
    cdir = KIMI_WORK / 'code'
    shutil.copytree(code, cdir, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.parquet', '*__tokenizer.json'))

    # fusion: drop the layer-69 probe (its weights are not attached); score GLM-5.3 first so the Kimi set gets the
    # remaining time (ll_member_k3 scores sets in fusion order) -> permute the feature columns with the sets
    S = json.load(open(cdir / KIMI_FUSION))
    S.pop('kp', None)
    assert S['sets'] == ['kint3', 'glm53q3'] and S['stats'] == ['mean', 'tail_mean'] and S['target'] == ['kimi-k3'], S['sets']
    perm = [2, 3, 0, 1]
    S['sets'] = ['glm53q3', 'kint3']
    S['features'] = [S['features'][i] for i in perm]
    S['mean'] = [S['mean'][i] for i in perm]
    S['scale'] = [S['scale'][i] for i in perm]
    S['W'] = np.asarray(S['W'], dtype=np.float64)[perm].tolist()
    json.dump(S, open(KIMI_WORK / 'fusion.json', 'w'))
    L = S['labels']

    test = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
    src, Z, zl, zi = _kimi_logits()
    if zi is not None:
        assert zi == test.id.astype(str).tolist(), 'Kimi: base logits are not in test order'
    zl = zl or sorted(L)
    Z = _log_softmax(Z[:, [zl.index(l) for l in L]])
    lo, hi = 0.05, 20.0                      # temperature t with mean entropy of log_softmax(t Z) == KIMI_E_REF
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if _entropy(_log_softmax(mid * Z)) > KIMI_E_REF:
            lo = mid
        else:
            hi = mid
    B = _log_softmax(mid * Z)
    rep.update(base=src, temperature=round(mid, 4))
    np.save(KIMI_WORK / 'blend.npy', B)

    out = KIMI_WORK / 'out.npy'
    if out.exists():
        out.unlink()
    budget = t_end - time.time() - 120
    cmd = [sys.executable, '-u', str(cdir / 'll_member_k3.py'), V1_TEST_CSV, str(KIMI_WORK / 'blend.npy'), '/tmp',
           str(KIMI_WORK / 'scratch'), str(out), '--fusion', str(KIMI_WORK / 'fusion.json'),
           '--set', f'glm53q3=gint4={cdir}/glm_prefix_ids.txt={cdir}', '--set', f'kint3=kint3={cdir}/kimi_prefix.txt={cdir}',
           '--budget', str(max(60.0, budget))]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONPATH=str(cdir))
    try:
        rep['exit'] = subprocess.run(cmd, env=env, timeout=max(60.0, t_end - time.time() - 60)).returncode
    except subprocess.TimeoutExpired:
        rep['exit'] = 'timeout'
    if not out.exists():
        rep['status'] = 'no fusion applied'
        return rep

    C = np.load(out)
    k = L.index('kimi-k3')
    old, new = B.argmax(1), C.argmax(1)
    moved = np.where(old != new)[0]          # the fusion only moves the kimi-k3 column
    sub = pd.read_parquet(OUT)
    assert sub.id.astype(str).tolist() == test.id.astype(str).tolist()
    labels_now = sub.model.to_numpy().copy()
    changed = 0
    for i in moved:
        if new[i] == k and labels_now[i] != 'kimi-k3':
            labels_now[i] = 'kimi-k3'; changed += 1
        elif old[i] == k and labels_now[i] == 'kimi-k3':
            labels_now[i] = L[new[i]]; changed += 1
    rep.update(moved=int(len(moved)), changed=changed, share=round(changed / len(sub), 4))
    if changed / len(sub) > KIMI_MAX_CHANGED:
        rep['status'] = 'skipped: too many changes'
        return rep
    tmp = KIMI_WORK / 'submission.tmp.parquet'
    pd.DataFrame({'id': sub.id, 'model': labels_now}).to_parquet(tmp, index=False)
    chk = pd.read_parquet(tmp)
    assert chk.id.tolist() == sub.id.tolist() and chk.model.isin(L).all()
    os.replace(tmp, OUT)
    rep['status'] = 'applied'
    return rep


if KIMI_ENABLED and FAST_COMMIT:
    print('Kimi assets ok:', _kimi_assets(), flush=True)   # the commit fails here if an input is missing

if KIMI_ENABLED and not FAST_COMMIT and os.path.exists(OUT):
    _kimi_t0 = time.time()
    try:
        _kimi_rep = _kimi_stage()
    except Exception as _e_kimi:
        _kimi_rep = {'status': 'failed (submission untouched)', 'error': repr(_e_kimi)[:300]}
    _kimi_rep['seconds'] = round(time.time() - _kimi_t0)
    print('Kimi stage:', json.dumps(_kimi_rep, default=str), flush=True)
'''

nb = json.loads(SRC.read_text())
cells = nb["cells"]
for i, old, new in EDITS:
    src = "".join(cells[i]["source"])
    if src.count(old) != 1:
        sys.exit(f"cell {i}: expected 1 match of {old!r}, found {src.count(old)}")
    cells[i]["source"] = src.replace(old, new).splitlines(keepends=True)

# the Kimi stage goes right after the class-LM cell (35), before the commit-only sample cell (36)
code_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": KIMI_CODE.splitlines(keepends=True)}
md_cell = {"cell_type": "markdown", "metadata": {}, "source": KIMI_MD.splitlines(keepends=True)}
assert "class-tagged LM member" in "".join(cells[35]["source"])
cells[36:36] = [md_cell, code_cell]

head = "".join(cells[0]["source"]).replace("# 🛡️ Robust variant (second final submission)", "# 🛡️🦉 Robust + Kimi-K3 variant", 1)
head = head.replace("Everything CV-backed is unchanged.", "Everything CV-backed is unchanged.\n\nOn top: GLM coverage 0.40 → 0.20 and V1 deadline 8.8 h → 7.6 h (local CV: no loss), and a new last stage that\nfuses the Kimi-K3 INT3 likelihood (see the Kimi section near the end).", 1)
cells[0]["source"] = head.splitlines(keepends=True)
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST.relative_to(ROOT), "cells:", len(cells))
