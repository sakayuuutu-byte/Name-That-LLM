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

# inputs that only the disabled comp stack (cell 24, COMP_SEC = 0) reads: dropped to stay under Kaggle's 50-input limit
UNUSED_INPUTS = [
    "seyitkaangunes/ntl-extra-api-passages", "abdullah1afify/ntl-generations", "dophuchung/ntl-proxy-generations",
    "zbigniewkirchner/ntl-qwen3-8b-lora-claude-head", "lucasboesen/ntl-free-proxy-generations", "nuridudak/ntl-two-stage-encoders",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset", "lucasboesen/name-that-llm-extract-encoders2",
    "lucasboesen/name-that-llm-electra-large-weights", "lucasboesen/name-that-llm-desklib-weights",
    "lucasboesen/name-that-llm-train-lora24-s7", "lucasboesen/name-that-llm-train-tokattn",
    "lucasboesen/name-that-llm-train-tokattn2", "vnton37nguyn/ntl-train-lora-qwen25-instyle",
]
KIMI_INPUTS = dict(
    datasets=["siddhantrajhans/name-that-llm-pipeline-code"],
    models=[f"andy2709/kimi-k3-int3-t4/pyTorch/int3-t4-p{i}/{2 if i == 7 else 1}" for i in range(8)]  # p7 is at version 2
         + [f"rameshln/ntl-glm53-int4-store/pyTorch/int4-g64-p{i}/1" for i in range(1, 7)],
)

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
# Two optional checks, both off by default (the normal submission is never affected by them):
#   KIMI_REHEARSAL_N > 0 : in the saved version (commit), run this stage on N official train rows with the public
#                          out-of-fold stack as the base -> the log shows time, rows read and the kimi-k3 recall change.
#   KIMI_DIAG = True     : DIAGNOSTIC SUBMISSION ONLY. Encodes the stage's outcome in the score band (see _kimi_diag).
import glob, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
KIMI_ENABLED = True
KIMI_END_H = 8.75            # everything ends this many hours after the notebook started (the limit is 9 h)
KIMI_MIN_S = 25 * 60         # skip when less time than this is left
KIMI_MAX_CHANGED = 0.06      # keep the submission untouched if the fusion would change more rows than this
KIMI_E_REF = 0.95            # mean entropy of the stack the fusion was fitted on (local CV: 0.93 to 1.04)
KIMI_FUSION = 'kint3_fusion_d9i_top3_kp69.json'
KIMI_WORK = Path('/kaggle/temp/kimi')
KIMI_REHEARSAL_N = 0         # e.g. 2699 (all train rows); commit only, needs GPU T4 x2, about 1 h
KIMI_REHEARSAL_S = 80 * 60   # time budget of the rehearsal
KIMI_DIAG = False            # True only in a separate diagnostic submission: it lowers that submission's score on purpose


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


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def _temper(Z):
    """log_softmax(t Z) with t chosen so the mean entropy equals KIMI_E_REF."""
    Z = _log_softmax(Z)
    lo, hi = 0.05, 20.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if _entropy(_log_softmax(mid * Z)) > KIMI_E_REF:
            lo = mid
        else:
            hi = mid
    return _log_softmax(mid * Z), mid


def _kimi_prepare(work):
    code = _kimi_assets()
    work.mkdir(parents=True, exist_ok=True)
    cdir = work / 'code'
    shutil.copytree(code, cdir, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.parquet', '*__tokenizer.json'))
    # drop the layer-69 probe (its weights are not attached); score GLM-5.3 first so the Kimi set gets the remaining
    # time (ll_member_k3 scores sets in fusion order) -> permute the feature columns together with the sets
    S = json.load(open(cdir / KIMI_FUSION))
    S.pop('kp', None)
    assert S['sets'] == ['kint3', 'glm53q3'] and S['stats'] == ['mean', 'tail_mean'] and S['target'] == ['kimi-k3'], S['sets']
    perm = [2, 3, 0, 1]
    S['sets'] = ['glm53q3', 'kint3']
    for key in ('features', 'mean', 'scale'):
        S[key] = [S[key][i] for i in perm]
    S['W'] = np.asarray(S['W'], dtype=np.float64)[perm].tolist()
    json.dump(S, open(work / 'fusion.json', 'w'))
    return cdir, S['labels']


def _kimi_fuse(work, cdir, test_csv, B, t_end):
    """Runs ll_member_k3 on base log-probs B (rows of test_csv, fusion label order); returns the fused matrix or None."""
    np.save(work / 'blend.npy', B)
    out = work / 'out.npy'
    if out.exists():
        out.unlink()
    cmd = [sys.executable, '-u', str(cdir / 'll_member_k3.py'), str(test_csv), str(work / 'blend.npy'), '/tmp',
           str(work / 'scratch'), str(out), '--fusion', str(work / 'fusion.json'),
           '--set', f'glm53q3=gint4={cdir}/glm_prefix_ids.txt={cdir}', '--set', f'kint3=kint3={cdir}/kimi_prefix.txt={cdir}',
           '--budget', str(max(60.0, t_end - time.time() - 120))]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONPATH=str(cdir))
    try:
        subprocess.run(cmd, env=env, timeout=max(60.0, t_end - time.time() - 60))
    except subprocess.TimeoutExpired:
        print('Kimi: ll_member_k3 timed out', flush=True)
    return np.load(out) if out.exists() else None


def _kimi_moves(B, C, L, labels_now):
    """Apply only the fusion's moves into / out of kimi-k3 to the current labels."""
    k = L.index('kimi-k3')
    old, new = B.argmax(1), C.argmax(1)
    labels_now = labels_now.copy()
    changed = 0
    for i in np.where(old != new)[0]:
        if new[i] == k and labels_now[i] != 'kimi-k3':
            labels_now[i] = 'kimi-k3'; changed += 1
        elif old[i] == k and labels_now[i] == 'kimi-k3':
            labels_now[i] = L[new[i]]; changed += 1
    return labels_now, changed


def _kimi_stage():
    rep = {'status': 'started'}
    t_end = NB_T0 + KIMI_END_H * 3600
    left = t_end - time.time()
    rep['left_s'] = round(left)
    if left < KIMI_MIN_S:
        rep['status'] = 'skipped_time'
        return rep
    cdir, L = _kimi_prepare(KIMI_WORK)
    test = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
    src = '/kaggle/temp/prefix-votes.npz' if os.path.exists('/kaggle/temp/prefix-votes.npz') else FINAL_LOGITS
    with np.load(src, allow_pickle=False) as z:
        key = 'logits' if 'logits' in z.files else 'logp' if 'logp' in z.files else z.files[0]
        Z = z[key].astype(np.float64)
        zl = [str(x) for x in z['labels']] if 'labels' in z.files else sorted(L)
        if 'ids' in z.files:
            assert [str(x) for x in z['ids']] == test.id.astype(str).tolist(), 'Kimi: base logits are not in test order'
    B, t = _temper(Z[:, [zl.index(l) for l in L]])
    rep.update(base=src, temperature=round(t, 4))
    C = _kimi_fuse(KIMI_WORK, cdir, V1_TEST_CSV, B, t_end)
    if C is None:
        rep['status'] = 'no_fusion'
        return rep
    sub = pd.read_parquet(OUT)
    assert sub.id.astype(str).tolist() == test.id.astype(str).tolist()
    labels_new, changed = _kimi_moves(B, C, L, sub.model.to_numpy())
    rep.update(changed=changed, share=round(changed / len(sub), 4))
    if changed / len(sub) > KIMI_MAX_CHANGED:
        rep['status'] = 'too_many_changes'
        return rep
    tmp = KIMI_WORK / 'submission.tmp.parquet'
    pd.DataFrame({'id': sub.id, 'model': labels_new}).to_parquet(tmp, index=False)
    chk = pd.read_parquet(tmp)
    assert chk.id.tolist() == sub.id.tolist() and chk.model.isin(L).all()
    os.replace(tmp, OUT)
    rep['status'] = 'applied'
    return rep


def _kimi_rehearsal(n):
    """Commit only: the same stage on n official train rows; base = public out-of-fold stack (5 stage-1 readers)."""
    from sklearn.metrics import balanced_accuracy_score as _ba
    t0 = time.time()
    work = Path('/kaggle/temp/kimi-rehearsal')
    cdir, L = _kimi_prepare(work)
    tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    tr = tr.sample(n=min(n, len(tr)), random_state=0).reset_index(drop=True)
    Z = 0.0
    for m in ('q14_seth', 'q38_mix', 'q25_v5e2', 'q14_gfl', 'q8_mix'):
        f = glob.glob(f'/kaggle/input/**/oof__{m}__stage1_on_train.npz', recursive=True)[0]
        with np.load(f, allow_pickle=False) as z:
            assert [str(x) for x in z['labels']] == L
            Z = Z + pd.DataFrame(z['lp'], index=[str(x) for x in z['ids']]).loc[tr.id].to_numpy(np.float64)
    B, t = _temper(Z)
    tr[['id', 'text']].to_csv(work / 'test.csv', index=False)
    C = _kimi_fuse(work, cdir, work / 'test.csv', B, time.time() + KIMI_REHEARSAL_S)
    y = tr.model.to_numpy()
    before = np.asarray(L)[B.argmax(1)]
    rep = {'rows': len(tr), 'temperature': round(t, 4), 'seconds': round(time.time() - t0)}
    if C is None:
        rep['status'] = 'no_fusion'
    else:
        after, changed = _kimi_moves(B, C, L, before)
        kim = y == 'kimi-k3'
        rep.update(status='applied', changed=changed, ba_before=round(_ba(y, before), 4), ba_after=round(_ba(y, after), 4),
                   kimi_recall_before=round(float((before[kim] == 'kimi-k3').mean()), 4),
                   kimi_recall_after=round(float((after[kim] == 'kimi-k3').mean()), 4))
    print('[kimi rehearsal]', json.dumps(rep), flush=True)
    print('[kimi rehearsal] note: the author fitted the fusion on these train rows, so the BA gain is optimistic; '
          'time and rows read are the point', flush=True)
    return rep


def _kimi_diag(rep):
    """DIAGNOSTIC SUBMISSION ONLY: keep a stable share f of the rows, set the rest to 'gpt-5.5'.
    f: applied 1.0 | no_fusion 0.75 | skipped_time 0.5 | anything else (errors, too many changes) 0.25.
    With a ~0.73 base the public score lands near 0.73 / 0.55 / 0.38 / 0.20, far apart against LB noise (~0.01)."""
    f = {'applied': 1.0, 'no_fusion': 0.75, 'skipped_time': 0.5}.get(rep.get('status'), 0.25)
    sub = pd.read_parquet(OUT)
    h = np.array([int(hashlib.md5(str(i).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for i in sub.id])
    sub.loc[h >= f, 'model'] = 'gpt-5.5'
    sub.to_parquet(OUT, index=False)
    print('Kimi DIAG: kept share', f, flush=True)


if KIMI_ENABLED and FAST_COMMIT:
    print('Kimi assets ok:', _kimi_assets(), flush=True)   # the commit fails here if an input is missing
    if KIMI_REHEARSAL_N > 0:
        _kimi_rehearsal(KIMI_REHEARSAL_N)

if KIMI_ENABLED and not FAST_COMMIT and os.path.exists(OUT):
    _kimi_t0 = time.time()
    try:
        _kimi_rep = _kimi_stage()
    except Exception as _e_kimi:
        _kimi_rep = {'status': 'failed', 'error': repr(_e_kimi)[:300]}
    _kimi_rep['seconds'] = round(time.time() - _kimi_t0)
    print('Kimi stage:', json.dumps(_kimi_rep, default=str), flush=True)
    if KIMI_DIAG:
        _kimi_diag(_kimi_rep)
'''

nb = json.loads(SRC.read_text())
cells = nb["cells"]
for i, old, new in EDITS:
    src = "".join(cells[i]["source"])
    if src.count(old) != 1:
        sys.exit(f"cell {i}: expected 1 match of {old!r}, found {src.count(old)}")
    cells[i]["source"] = src.replace(old, new).splitlines(keepends=True)

# drop the unused inputs from the presence checks (cells 3, 6, 7: the _SLUGS lists)
import ast, re
_drop = {u.split("/")[1] for u in UNUSED_INPUTS}
for i in (3, 6, 7):
    src = "".join(cells[i]["source"])
    m = re.search(r"_SLUGS = (\[.*?\])", src, re.S)
    slugs = ast.literal_eval(m.group(1))
    assert _drop <= set(slugs), (i, _drop - set(slugs))
    src = src[:m.start(1)] + json.dumps([x for x in slugs if x not in _drop]) + src[m.end(1):]
    cells[i]["source"] = src.splitlines(keepends=True)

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
