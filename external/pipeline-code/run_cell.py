# The final notebook's run cell (entry s1set4q4ln). It runs the readers (infer_lora.py, infer_lora5.py), the n-gram
# (infer_ngram.py) and the prompt groups (qwen_groups.py), applies the stacker (s1set4_C0.1_stack.json), the GLM and Kimi
# likelihood fusions (ll_member.py with s1set4pb_C0.1_glm.json and kimi_fusion_s1set4pb.json), the ATLAS family fusions
# (atlas_member*.py with atl_fusion_s1_s1set4_t4.json and atl_fusion_avg14g_s1set4_t4.json) and the late Qwen3.8-27B
# reader (q38r) at weight 0.2, and writes submission.csv. The notebook's first cell writes the scripts of this dataset to
# /kaggle/working and installs offline wheels; inputs are found by file name under /kaggle/input. The compiled llama.cpp
# scorer and the base-model copies it needs come with the runnable notebook.
import subprocess, sys, os, numpy as np, pandas as pd, json, time as _tm
_T0 = _tm.time()
sys.path.insert(0, '/kaggle/working')
_cd = [d for d in {__import__('os').path.dirname(p) for p in __import__('glob').glob('/kaggle/input/**/test.csv', recursive=True)} if __import__('os').path.exists(d + '/train.csv')]
COMP = sorted(_cd, key=lambda d: ('name-that-llm' not in d, len(d)))[0] if _cd else '/kaggle/input/competitions/name-that-llm'
NGRAM_W, TWIN_T, TWIN_TH, LIGHT, GLM_FUSION, LL_FUSIONS = (1.0, 0.0, 0.9, 1, '', 's1set4pb_C0.1_glm.json,kimi_fusion_s1set4pb.json')
STACKER, SINKHORN = ('s1set4_C0.1_stack.json', 0.0)
Q27L_W, Q27_CAP = (0.2, 6600)
_Q27L = None
_stem1 = lambda x: x[:-2] if x.endswith('s1') else x
TWIN_LATE, TWIN_STEP, TWIN_CAP, GROUP_SIM = (1, 0.0, 1.0, 0.7)

def _capped_agglo(S, cap=18, thr=0.02):
    n = len(S)
    A = S.astype(np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new
        A[:, i] = new
        A[i, i] = -np.inf
        A[j] = -np.inf
        A[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab

def _groups(csv, out):
    import glob as _gl
    _nd = os.path.dirname(_gl.glob('/kaggle/input/**/ntl-native-q8-multidepth-fivefold-0679/manifest.json', recursive=True)[0])
    _nb = [os.path.dirname(_c) for _c in _gl.glob('/kaggle/input/**/config.json', recursive=True) if '/qwen-3-embedding/' in _c.lower() and '/8b/' in _c.lower()][0]
    os.makedirs('/kaggle/temp/qgroups', exist_ok=True)
    _rc = subprocess.run([sys.executable, '-u', '/kaggle/working/qwen_groups.py', '--base', _nb, '--assets', _nd, '--query', csv, '--out', out, '--work', '/kaggle/temp/qgroups'], timeout=3600, env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')).returncode
    _E = np.load(out).astype(np.float32)
    assert _rc == 0 and np.isfinite(_E).all(), ('qwen groups', _rc)
    return _capped_agglo(_E @ _E.T, 18, GROUP_SIM)

def _twin_late(B, g, step, cap):
    g = np.unique(np.asarray(g), return_inverse=True)[1]
    cnt = np.bincount(g)
    m = cnt[g]
    mu = np.zeros((g.max() + 1, B.shape[1]))
    np.add.at(mu, g, B)
    mu /= cnt[:, None]
    mu = mu[g]
    t = np.where((m >= 2) & (m <= 18), np.minimum(cap, step * (m - 1.0)), 0.0)[:, None]
    return B + t * (B - mu + B.mean(0, keepdims=True))
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
ATLAS_FUSION, ATLAS_REF, ATLAS_STATE = ('atl_fusion_s1_s1set4_t4.json', 'atl_ref16_t4.npz', 'atl8_stage1.safetensors')

def _atl_paths():
    import glob
    f = glob.glob('/kaggle/input/**/' + ATLAS_FUSION, recursive=True)[0]
    st = glob.glob('/kaggle/input/**/' + ATLAS_STATE, recursive=True)[0]
    ref = glob.glob('/kaggle/input/**/' + ATLAS_REF, recursive=True)[0]
    return (json.load(open(f)), st, ref, base_dir('/qwen-3/', '/8b-base/'))

def _atl_top(Z, k, cols):
    return np.isin(np.argsort(-np.asarray(Z), 1)[:, :k], cols).any(1)

def _atl_apply(Z, XG, XC, J):
    Z = np.array(Z, dtype=np.float64)
    out = []
    for fam, X in (('gpt', XG), ('claude', XC)):
        f = J[fam]
        ok = np.isfinite(X).all(1)
        r = _atl_top(Z, f['topk'], f['cols']) & ok
        Xc = X[r] - X[r].mean(1, keepdims=True)
        Z[np.ix_(r, f['cols'])] += (Xc - np.array(f['mean'])) / np.array(f['scale']) @ np.array(f['W'])
        out.append(int(r.sum()))
    return (Z, out[0], out[1])

def _atl_run(csv, rows_g, rows_c, J, st, ab, budget, tag):
    np.save('/kaggle/working/atl_rows_g.npy', rows_g)
    np.save('/kaggle/working/atl_rows_c.npy', rows_c)
    cmd = [sys.executable, '-u', '/kaggle/working/' + ATLAS_SCRIPT, csv, ab, st, '--budget', str(budget), '--job', '/kaggle/working/atl_rows_g.npy:' + ','.join(map(str, J['gpt']['sources'])) + ':/kaggle/working/atl_' + tag + '_g.npy', '--job', '/kaggle/working/atl_rows_c.npy:' + ','.join(map(str, J['claude']['sources'])) + ':/kaggle/working/atl_' + tag + '_c.npy']
    try:
        rc = subprocess.run(cmd, timeout=budget + 900).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    g = np.load('/kaggle/working/atl_' + tag + '_g.npy') if os.path.exists('/kaggle/working/atl_' + tag + '_g.npy') else np.full((len(rows_g), len(J['gpt']['sources'])), np.nan)
    c = np.load('/kaggle/working/atl_' + tag + '_c.npy') if os.path.exists('/kaggle/working/atl_' + tag + '_c.npy') else np.full((len(rows_c), len(J['claude']['sources'])), np.nan)
    return (rc, g, c)
ATLAS2_FUSION, ATLAS2_REF, ATLAS2_STATE, ATLAS2_BASE = ('atl_fusion_avg14g_s1set4_t4.json', 'atl_ref16_14g.npz', 'atl14_stage1.safetensors', '14b-base')
ATLAS2_ARGS, ATLAS_CAP, ATLAS_SCRIPT = ('--emb_cpu --bs 8 --lchunk 16', 6300, 'atlas_member2.py')

def _atl_paths2():
    import glob
    f = glob.glob('/kaggle/input/**/' + ATLAS2_FUSION, recursive=True)[0]
    st = glob.glob('/kaggle/input/**/' + ATLAS2_STATE, recursive=True)[0]
    ref = glob.glob('/kaggle/input/**/' + ATLAS2_REF, recursive=True)[0]
    return (json.load(open(f)), st, ref, base_dir('/qwen-3/', '/' + ATLAS2_BASE + '/'))

def _atl_run2(csv, rows_g, rows_c, J, st, ab, budget, tag):
    np.save('/kaggle/working/atl2_rows_g.npy', rows_g)
    np.save('/kaggle/working/atl2_rows_c.npy', rows_c)
    cmd = [sys.executable, '-u', '/kaggle/working/atlas_member2.py', csv, ab, st, '--budget', str(budget)] + ATLAS2_ARGS.split() + ['--job', '/kaggle/working/atl2_rows_g.npy:' + ','.join(map(str, J['gpt']['sources'])) + ':/kaggle/working/atl_' + tag + '_g.npy', '--job', '/kaggle/working/atl2_rows_c.npy:' + ','.join(map(str, J['claude']['sources'])) + ':/kaggle/working/atl_' + tag + '_c.npy']
    try:
        rc = subprocess.run(cmd, timeout=budget + 900).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    g = np.load('/kaggle/working/atl_' + tag + '_g.npy') if os.path.exists('/kaggle/working/atl_' + tag + '_g.npy') else np.full((len(rows_g), len(J['gpt']['sources'])), np.nan)
    c = np.load('/kaggle/working/atl_' + tag + '_c.npy') if os.path.exists('/kaggle/working/atl_' + tag + '_c.npy') else np.full((len(rows_c), len(J['claude']['sources'])), np.nan)
    return (rc, g, c)

def _atl_apply2(Z, XG, XC, XG2, XC2, J2, J1):
    Z = np.array(Z, dtype=np.float64)
    out = []
    cen = lambda X: X - X.mean(1, keepdims=True)
    for fam, A, Bm in (('gpt', XG, XG2), ('claude', XC, XC2)):
        f2, f1 = (J2[fam], J1[fam])
        cols = f2['cols']
        assert list(f1['cols']) == list(cols) and f1['topk'] == f2['topk']
        ok1 = np.isfinite(A).all(1)
        ok2 = ok1 & np.isfinite(Bm).all(1)
        r = _atl_top(Z, f2['topk'], cols)
        r2, r1 = (r & ok2, r & ok1 & ~ok2)
        if r2.any():
            x = (cen(A[r2]) - np.array(f2['z1_mean'])) / np.array(f2['z1_std']) + (cen(Bm[r2]) - np.array(f2['z2_mean'])) / np.array(f2['z2_std'])
            Z[np.ix_(r2, cols)] += (x - np.array(f2['mean'])) / np.array(f2['scale']) @ np.array(f2['W'])
        if r1.any():
            Z[np.ix_(r1, cols)] += (cen(A[r1]) - np.array(f1['mean'])) / np.array(f1['scale']) @ np.array(f1['W'])
        out += [int((r2 | r1).sum()), int(r2.sum())]
    return (Z, out[0], out[2], out[1], out[3])

def _atl_run2g(csv, rows_m, rows_g, rows_c, J, st, ab, budget, tag):
    np.save('/kaggle/working/atl2_rows_m.npy', rows_m)
    np.save('/kaggle/working/atl2_rows_g.npy', rows_g)
    np.save('/kaggle/working/atl2_rows_c.npy', rows_c)
    outs = {k: '/kaggle/working/atl_' + tag + '_' + k + '.npy' for k in ('m', 'g', 'c')}
    cmd = [sys.executable, '-u', '/kaggle/working/atlas_member2.py', csv, ab, st, '--budget', str(budget)] + ATLAS2_ARGS.split() + ['--job', '/kaggle/working/atl2_rows_m.npy:' + ','.join(map(str, J['gemini']['sources'])) + ':' + outs['m'], '--job', '/kaggle/working/atl2_rows_g.npy:' + ','.join(map(str, J['gpt']['sources'])) + ':' + outs['g'], '--job', '/kaggle/working/atl2_rows_c.npy:' + ','.join(map(str, J['claude']['sources'])) + ':' + outs['c']]
    try:
        rc = subprocess.run(cmd, timeout=budget + 900).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    res = []
    for k, rows, fam in (('m', rows_m, 'gemini'), ('g', rows_g, 'gpt'), ('c', rows_c, 'claude')):
        res.append(np.load(outs[k]) if os.path.exists(outs[k]) else np.full((len(rows), len(J[fam]['sources'])), np.nan))
    return (rc,) + tuple(res)

def _atl_apply_gem(Z, XM, f):
    Z = np.array(Z, dtype=np.float64)
    ok = np.isfinite(XM).all(1)
    r = _atl_top(Z, f['topk'], f['cols']) & ok
    if r.any():
        Xc = XM[r] - XM[r].mean(1, keepdims=True)
        Z[np.ix_(r, f['cols'])] += (Xc - np.array(f['mean'])) / np.array(f['scale']) @ np.array(f['W'])
    return (Z, int(r.sum()))
_t = pd.read_csv(COMP + '/test.csv')
if LIGHT and len(_t) < 50:
    from twin import twin_adjust
    _tr = pd.read_csv(COMP + '/train.csv').sample(400, random_state=0)
    _B = np.log(np.random.default_rng(0).dirichlet(np.ones(18), len(_tr)))
    _B2 = twin_adjust(_B, _tr['text'].tolist(), TWIN_TH, max(TWIN_T, 1.0))
    assert _B2.shape == _B.shape and np.isfinite(_B2).all()
    pd.DataFrame({'id': _t['id'], 'model': LABELS[0]}).to_parquet('/kaggle/working/submission.parquet', index=False)
    if GLM_FUSION:
        import glob
        _n = {p: len(glob.glob('/kaggle/input/**/' + p, recursive=True)) for p in ('score_stream', GLM_FUSION, 'flash_iq3xxs-seg*.gguf', 'glm53_iq3xxs-seg*.gguf', 'flash__tokenizer.json', 'glm53__tokenizer.json')}
        print('GLM inputs', _n)
        assert _n['flash_iq3xxs-seg*.gguf'] == 6 and _n['glm53_iq3xxs-seg*.gguf'] == 19 and all(_n.values()), _n
    if LL_FUSIONS:
        import glob
        _p = ['score_stream', 'tok_gguf'] + LL_FUSIONS.split(',')
        if 'glm' in LL_FUSIONS:
            _p += ['flash_iq3xxs-seg*.gguf', 'glm53_iq3xxs-seg*.gguf', 'flash__tokenizer.json', 'glm53__tokenizer.json']
        if 'kimi' in LL_FUSIONS:
            _p += ['kimik3-iq2xxs-L*.gguf', 'kimi_prefix.txt']
        _n = {p: len(glob.glob('/kaggle/input/**/' + p, recursive=True)) for p in _p}
        print('LL inputs', _n)
        assert all(_n.values()) and _n.get('flash_iq3xxs-seg*.gguf', 6) == 6 and (_n.get('glm53_iq3xxs-seg*.gguf', 19) == 19) and (_n.get('kimik3-iq2xxs-L*.gguf', 92) == 92), _n
    if STACKER:
        import glob
        _ns = len(glob.glob('/kaggle/input/**/' + STACKER, recursive=True))
        print('STACKER file', _ns)
        assert _ns >= 1
        _S0 = json.load(open(glob.glob('/kaggle/input/**/' + STACKER, recursive=True)[0]))
        _sp0 = json.load(open('/kaggle/working/members.json'))
        assert [_stem1(m['name']) for m in _sp0] == [_stem1(m) for m in _S0['members']], ('stacker members differ from the notebook members', [m['name'] for m in _sp0], _S0['members'])
        print('STACKER members match the notebook members', flush=True)
    if ATLAS_FUSION:
        _J, _st, _ref, _ab = _atl_paths()
        _R = np.load(_ref, allow_pickle=True)
        _ta = __import__('time').time()
        _trall = pd.read_csv(COMP + '/train.csv')
        _trall['id'] = _trall['id'].astype(str)
        _pos = pd.Index(_trall['id']).get_indexer(list(_R['ids'].astype(str)))
        assert (_pos >= 0).all(), 'reference ids missing'
        _trall.iloc[_pos][['id', 'text']].to_csv('/kaggle/working/atl_ref.csv', index=False)
        _rc, _g, _c = _atl_run('/kaggle/working/atl_ref.csv', np.arange(16), np.arange(16), _J, _st, _ab, 1800, 'ref')
        _cen = lambda X: X - X.mean(1, keepdims=True)
        _dg, _dc = (np.abs(_cen(_g) - _cen(_R['gpt'])).max(), np.abs(_cen(_c) - _cen(_R['claude'])).max())
        print('ATLAS check: exit %d in %.0f s | family-centred max abs diff vs reference: GPT %.4f, Claude %.4f | raw %.4f' % (_rc, __import__('time').time() - _ta, _dg, _dc, max(np.abs(_g - _R['gpt']).max(), np.abs(_c - _R['claude']).max())), flush=True)
        assert _rc == 0 and _dg < 0.01 and (_dc < 0.01), 'ATLAS features differ from the reference'
        _J2, _st2, _ref2, _ab2 = _atl_paths2()
        _R2 = np.load(_ref2, allow_pickle=True)
        _ta = __import__('time').time()
        _pos2 = pd.Index(_trall['id']).get_indexer(list(_R2['ids'].astype(str)))
        assert (_pos2 >= 0).all(), 'reference ids missing (ATLAS2)'
        _trall.iloc[_pos2][['id', 'text']].to_csv('/kaggle/working/atl_ref2.csv', index=False)
        _rc2, _m2, _g2, _c2 = _atl_run2g('/kaggle/working/atl_ref2.csv', np.arange(16), np.arange(16), np.arange(16), _J2, _st2, _ab2, 2400, 'ref2')
        _dm2 = np.abs(_cen(_m2) - _cen(_R2['gemini'])).max()
        print('ATLAS2 Gemini check: family-centred max abs diff vs reference %.4f' % _dm2, flush=True)
        assert _dm2 < 0.05, 'ATLAS2 Gemini features differ from the reference'
        _dg2, _dc2 = (np.abs(_cen(_g2) - _cen(_R2['gpt'])).max(), np.abs(_cen(_c2) - _cen(_R2['claude'])).max())
        print('ATLAS2 check: exit %d in %.0f s | family-centred max abs diff vs reference: GPT %.4f, Claude %.4f' % (_rc2, __import__('time').time() - _ta, _dg2, _dc2), flush=True)
        assert _rc2 == 0 and _dg2 < 0.01 and (_dc2 < 0.01), 'ATLAS2 features differ from the reference'
    _trg = pd.read_csv(COMP + '/train.csv', dtype={'id': str})
    _pp = sorted(_trg['prompt_id'].unique())
    _g20 = set(_pp[:20])
    _cal = pd.concat([_trg[_trg['prompt_id'].isin(_g20)], _trg[~_trg['prompt_id'].isin(_g20)].groupby('prompt_id').head(1)]).reset_index(drop=True)
    _cal[['id', 'text']].to_csv('/kaggle/working/group_cal.csv', index=False)
    _g0 = _tm.time()
    _Gc = _groups('/kaggle/working/group_cal.csv', '/kaggle/temp/qgroups/group_cal.npy')
    _same = _cal['prompt_id'].values[:, None] == _cal['prompt_id'].values[None, :]
    _pair = _Gc[:, None] == _Gc[None, :]
    _off = ~np.eye(len(_cal), dtype=bool)
    _prec = (_same & _pair & _off).sum() / max((_pair & _off).sum(), 1)
    _rec = (_same & _pair & _off).sum() / max((_same & _off).sum(), 1)
    print('GROUP check: %d rows in %.0f s | pair precision %.3f, recall %.3f' % (len(_cal), _tm.time() - _g0, _prec, _rec), flush=True)
    assert _prec > 0.9 and _rec > 0.8, 'qwen grouping looks broken'
    _tw = _twin_late(np.random.default_rng(0).normal(size=(len(_cal), 18)), _Gc, TWIN_STEP, TWIN_CAP)
    assert _tw.shape == (len(_cal), 18) and np.isfinite(_tw).all()
    _trq = pd.read_csv(COMP + '/train.csv').sample(32, random_state=1)
    _trq[['id', 'text', 'model']].to_csv('/kaggle/working/q27_probe.csv', index=False)
    _q0 = _tm.time()
    import glob as _gq
    _mj = {'name': 'q38r', 'base': os.path.dirname(_gq.glob('/kaggle/input/**/check_l63_mean.npy', recursive=True)[0]), 'state': _gq.glob('/kaggle/input/**/q38r__full.pt', recursive=True)[0], 'args': _gq.glob('/kaggle/input/**/q38r__args.json', recursive=True)[0], 'bs': 16}
    _qr = subprocess.run([sys.executable, '-u', '/kaggle/working/infer_lora5.py', '--one', json.dumps(_mj), '/kaggle/working/q27_probe.csv', '1'])
    _q = np.load('/kaggle/working/lp_q38r_probe.npy')
    _qa = float((np.array(LABELS)[_q.argmax(1)] == _trq['model'].values).mean())
    print('Q27 check: exit %d, 32 train rows in %.0f s, accuracy %.3f (the full-train model has seen them), mean top probability %.3f, weights %s' % (_qr.returncode, _tm.time() - _q0, _qa, float(np.exp(_q).max(1).mean()), _mj['state']), flush=True)
    assert _qr.returncode == 0 and np.isfinite(_q).all() and (_qa >= 0.5), 'the 27B member does not load as trained'
    print('LIGHT commit: placeholder written, members skipped')
else:
    _G, _GRPS = (None, 0.0)
    if TWIN_LATE > 0:
        _g0 = _tm.time()
        try:
            _G = _groups(COMP + '/test.csv', '/kaggle/temp/qgroups/group_emb.npy')
            _sz = np.bincount(_G)[_G]
            _in = (_sz >= 2) & (_sz <= 18)
            print('test groups: %d rows, share in groups of 2 to 18 %.3f, row-weighted mean size %.2f, sizes %s, %.0f s' % (len(_G), _in.mean(), _sz[_in].mean() if _in.any() else 0.0, np.bincount(np.bincount(_G)).tolist()[:20], _tm.time() - _g0), flush=True)
        except Exception as _e:
            _G = None
            print('test groups skipped:', repr(_e)[:300], flush=True)
        _GRPS = _tm.time() - _g0
    if _G is not None:
        _E = np.load('/kaggle/temp/qgroups/group_emb.npy').astype(np.float32)
        _mates = []
        for _i in range(len(_G)):
            _o = np.flatnonzero(_G == _G[_i])
            _o = _o[_o != _i]
            _mates.append([int(_j) for _j in _o[np.argsort(-(_E[_o] @ _E[_i]))][:3][::-1]] if 1 <= len(_o) <= 17 else [])
        json.dump(_mates, open('/kaggle/working/mates.json', 'w'))
        print('mates: rows with at least one', sum((1 for _m in _mates if _m)), 'of', len(_mates), '| mean number %.2f' % np.mean([len(_m) for _m in _mates]), flush=True)
    elif os.path.exists('/kaggle/working/mates.json'):
        os.remove('/kaggle/working/mates.json')
    if _G is not None:
        _gid = np.unique(np.asarray(_G), return_inverse=True)[1]
        _gc = np.bincount(_gid)
        _chunks = []
        for _v in range(len(_gc)):
            _o = [int(_j) for _j in np.flatnonzero(_gid == _v)]
            if not 2 <= len(_o) <= 18:
                _chunks += [[_j] for _j in _o]
                continue
            _nc = -(-len(_o) // 4)
            _szs = [len(_o) // _nc + (1 if _q < len(_o) % _nc else 0) for _q in range(_nc)]
            for _sz in _szs:
                _a = _o[0]
                _r = np.array(_o[1:], dtype=int)
                _take = [_a] + [int(_j) for _j in _r[np.argsort(-(_E[_r] @ _E[_a]))][:_sz - 1]] if len(_r) else [_a]
                _chunks.append(_take)
                _o = [_j for _j in _o if _j not in _take]
        assert sorted((_j for _c in _chunks for _j in _c)) == list(range(len(_G)))
        json.dump(_chunks, open('/kaggle/working/groups.json', 'w'))
        print('chunks for the set members:', len(_chunks), '| sizes 1/2/3/4', np.bincount([len(_c) for _c in _chunks], minlength=5)[1:].tolist(), flush=True)
    elif os.path.exists('/kaggle/working/groups.json'):
        os.remove('/kaggle/working/groups.json')
    ng = subprocess.Popen([sys.executable, '-u', '/kaggle/working/infer_ngram.py'] + '190000 0'.split()) if NGRAM_W > 0 else None
    if len(_t) < 50:
        _tr = pd.read_csv(COMP + '/train.csv').sample(400, random_state=0)
        _tr.to_csv('/kaggle/working/probe.csv', index=False)
        import time as _time
        _p0 = _time.time()
        subprocess.run([sys.executable, '-u', '/kaggle/working/infer_lora.py', '/kaggle/working/members.json', '/kaggle/working/probe.csv'])
        print('PROBE seconds for 400 rows: %.0f (about %.0f s for 4000)' % (_time.time() - _p0, 10 * (_time.time() - _p0)), flush=True)
    r = subprocess.run([sys.executable, '-u', '/kaggle/working/infer_lora.py', '/kaggle/working/members.json'])
    if os.path.exists('/kaggle/working/submission.parquet'):
        os.remove('/kaggle/working/submission.parquet')
    if ng is not None:
        ng.wait()
    test = pd.read_csv(COMP + '/test.csv')
    spec = json.load(open('/kaggle/working/members.json'))
    blend = 0
    ws = 0
    for m in spec:
        f = '/kaggle/working/lp_' + m['name'] + '.npy'
        if os.path.exists(f):
            blend = blend + m['w'] * np.load(f)
            ws += m['w']
    if NGRAM_W > 0 and os.path.exists('/kaggle/working/lp_ngram.npy'):
        blend = blend + NGRAM_W * np.load('/kaggle/working/lp_ngram.npy')
        ws += NGRAM_W
    assert ws > 0, 'no member output'
    if STACKER:
        import glob
        _S = json.load(open(glob.glob('/kaggle/input/**/' + STACKER, recursive=True)[0]))
        assert [_stem1(m['name']) for m in spec] == [_stem1(m) for m in _S['members']], ([m['name'] for m in spec], _S['members'])
        _lg = (blend - np.array(_S['mean'])) / np.array(_S['scale']) @ np.array(_S['coef']).T + np.array(_S['intercept'])
        blend = _lg - _lg.max(1, keepdims=True)
        blend = blend - np.log(np.exp(blend).sum(1, keepdims=True))
        print('stacker applied:', STACKER, flush=True)
    try:
        _q0 = _tm.time()
        import glob as _gq
        _mj = {'name': 'q38r', 'base': os.path.dirname(_gq.glob('/kaggle/input/**/check_l63_mean.npy', recursive=True)[0]), 'state': _gq.glob('/kaggle/input/**/q38r__full.pt', recursive=True)[0], 'args': _gq.glob('/kaggle/input/**/q38r__args.json', recursive=True)[0], 'bs': 16}
        if os.path.exists('/kaggle/working/lp_q38r.npy'):
            os.remove('/kaggle/working/lp_q38r.npy')
        _qr = subprocess.run([sys.executable, '-u', '/kaggle/working/infer_lora5.py', '--one', json.dumps(_mj), COMP + '/test.csv', '0'], timeout=Q27_CAP)
        _Q27L = np.load('/kaggle/working/lp_q38r.npy').astype(np.float64)
        assert _qr.returncode == 0 and _Q27L.shape == np.asarray(blend).shape and np.isfinite(_Q27L).all()
        _Q27L = _Q27L - _Q27L.max(1, keepdims=True)
        _Q27L = _Q27L - np.log(np.exp(_Q27L).sum(1, keepdims=True))
        print('Q27 scored the test: %d rows in %.0f s, agrees with the stacker on %.3f of rows' % (len(_Q27L), _tm.time() - _q0, (_Q27L.argmax(1) == np.asarray(blend).argmax(1)).mean()), flush=True)
    except Exception as _e:
        print('Q27 failed:', repr(_e)[:300], flush=True)
        raise RuntimeError('strict entry: the 27B stage failed, no fallback')
    _ATL = None
    _XM2 = None
    if ATLAS_FUSION:
        try:
            _a0 = _tm.time()
            _J, _st, _ref, _ab = _atl_paths()
            _Pz = np.asarray(blend)
            _rows = {}
            for _fam in ('gpt', 'claude'):
                _f = _J[_fam]
                _r = np.where(_atl_top(_Pz, _f['topk'], _f['cols']))[0]
                _e = np.exp(_Pz[_r] - _Pz[_r].max(1, keepdims=True))
                _rows[_fam] = _r[np.argsort(-(_e[:, _f['cols']].sum(1) / _e.sum(1)))]
            _bud = max(0, min(ATLAS_CAP, 31000 - (_tm.time() - _T0 - _GRPS) - 18000))
            print('ATLAS rows: GPT', len(_rows['gpt']), 'Claude', len(_rows['claude']), '| budget', int(_bud), 's', flush=True)
            if _bud > 300:
                _rc, _g, _c = _atl_run(COMP + '/test.csv', _rows['gpt'], _rows['claude'], _J, _st, _ab, _bud, 'test')
                _XG = np.full((len(_Pz), _g.shape[1]), np.nan)
                _XG[_rows['gpt']] = _g
                _XC = np.full((len(_Pz), _c.shape[1]), np.nan)
                _XC[_rows['claude']] = _c
                _ATL = (_J, _XG, _XC)
                print('ATLAS scored: GPT %d/%d, Claude %d/%d rows in %.0f s (exit %d)' % (np.isfinite(_g).all(1).sum(), len(_g), np.isfinite(_c).all(1).sum(), len(_c), _tm.time() - _a0, _rc), flush=True)
                _left = _bud - (_tm.time() - _a0)
                print('ATLAS2 budget', int(_left), 's', flush=True)
                if _left > 300:
                    try:
                        _J2, _st2, _ref2, _ab2 = _atl_paths2()
                        _a1 = _tm.time()
                        _fm = _J2['gemini']
                        _rm = np.where(_atl_top(_Pz, _fm['topk'], _fm['cols']))[0]
                        _em = np.exp(_Pz[_rm] - _Pz[_rm].max(1, keepdims=True))
                        _rm = _rm[np.argsort(-(_em[:, _fm['cols']].sum(1) / _em.sum(1)))]
                        print('ATLAS2 Gemini rows', len(_rm), flush=True)
                        _rc2, _m2, _g2, _c2 = _atl_run2g(COMP + '/test.csv', _rm, _rows['gpt'], _rows['claude'], _J2, _st2, _ab2, _left, 'test2')
                        _XM2 = np.full((len(_Pz), _m2.shape[1]), np.nan)
                        _XM2[_rm] = _m2
                        print('ATLAS2 Gemini scored %d/%d' % (np.isfinite(_m2).all(1).sum(), len(_m2)), flush=True)
                        _XG2 = np.full((len(_Pz), _g2.shape[1]), np.nan)
                        _XG2[_rows['gpt']] = _g2
                        _XC2 = np.full((len(_Pz), _c2.shape[1]), np.nan)
                        _XC2[_rows['claude']] = _c2
                        _ATL = (_J, _XG, _XC, _J2, _XG2, _XC2)
                        print('ATLAS2 scored: GPT %d/%d, Claude %d/%d rows in %.0f s (exit %d)' % (np.isfinite(_g2).all(1).sum(), len(_g2), np.isfinite(_c2).all(1).sum(), len(_c2), _tm.time() - _a1, _rc2), flush=True)
                    except Exception as _e:
                        print('ATLAS2 skipped:', repr(_e)[:300], flush=True)
        except Exception as _e:
            print('ATLAS skipped:', repr(_e)[:300], flush=True)
    if GLM_FUSION:
        import glob, shutil, time as _tg
        _g0 = _tg.time()
        try:
            np.save('/kaggle/working/blend.npy', blend)
            _L = '/tmp/llseg'
            os.makedirs(_L, exist_ok=True)
            _src = os.path.dirname(glob.glob('/kaggle/input/**/score_stream', recursive=True)[0])
            for _f in os.listdir(_src):
                shutil.copy(os.path.join(_src, _f), _L)
            os.chmod(_L + '/score_stream', 493)
            _A = os.path.dirname(glob.glob('/kaggle/input/**/' + GLM_FUSION, recursive=True)[0])
            _tok = {}
            for _k in ('flash', 'glm53'):
                _d = '/tmp/tok_' + _k
                os.makedirs(_d, exist_ok=True)
                _tok[_k] = _d
                for _f in glob.glob(_A + '/' + _k + '__*'):
                    shutil.copy(_f, os.path.join(_d, os.path.basename(_f).split('__', 1)[1]))
            _seg = lambda pat: ','.join(sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True), key=lambda q: int(os.path.basename(q).split('-seg')[1][:2])))
            _env = dict(os.environ, LD_LIBRARY_PATH=_L + ':/usr/local/cuda/lib64:' + os.environ.get('LD_LIBRARY_PATH', ''))
            _r = subprocess.run([sys.executable, '-u', '/kaggle/working/glm_member2.py', COMP + '/test.csv', '/kaggle/working/blend.npy', _A + '/' + GLM_FUSION, _L + '/score_stream', '/tmp/glmw', '/kaggle/working/blend_glm.npy', '--model', 'glmfq3c=' + _tok['flash'] + '=' + _seg('flash_iq3xxs-seg*.gguf'), '--model', 'glm53q3=' + _tok['glm53'] + '=' + _seg('glm53_iq3xxs-seg*.gguf'), '--budget', str(max(600, 31000 - (_tm.time() - _T0)))], env=_env)
            if _r.returncode == 0 and os.path.exists('/kaggle/working/blend_glm.npy'):
                blend = np.load('/kaggle/working/blend_glm.npy')
            print('GLM fusion: exit %d after %.0f s' % (_r.returncode, _tg.time() - _g0), flush=True)
        except Exception as _e:
            print('GLM fusion skipped:', repr(_e)[:300], flush=True)
    if LL_FUSIONS:
        import glob, shutil, re as _re, time as _tg
        _g0 = _tg.time()
        try:
            np.save('/kaggle/working/blend.npy', blend)
            _L = '/tmp/llseg'
            os.makedirs(_L, exist_ok=True)
            _src = os.path.dirname(glob.glob('/kaggle/input/**/tok_gguf', recursive=True)[0])
            for _f in os.listdir(_src):
                shutil.copy(os.path.join(_src, _f), _L)
            for _b in ('score_stream', 'tok_gguf'):
                os.chmod(_L + '/' + _b, 493)
            _LR = '/tmp/llseg_r'
            os.makedirs(_LR, exist_ok=True)
            for _f in os.listdir(_L):
                shutil.copy(os.path.join(_L, _f), _LR)
            shutil.copy(glob.glob('/kaggle/input/**/score_stream_r', recursive=True)[0], _LR + '/score_stream')
            os.chmod(_LR + '/score_stream', 493)
            _args = []
            for _f in LL_FUSIONS.split(','):
                _args += ['--fusion', glob.glob('/kaggle/input/**/' + _f, recursive=True)[0]]
            if 'glm' in LL_FUSIONS:
                _A = os.path.dirname(glob.glob('/kaggle/input/**/flash__tokenizer.json', recursive=True)[0])
                _tok = {}
                for _k in ('flash', 'glm53'):
                    _d = '/tmp/tok_' + _k
                    os.makedirs(_d, exist_ok=True)
                    _tok[_k] = _d
                    for _f in glob.glob(_A + '/' + _k + '__*'):
                        shutil.copy(_f, os.path.join(_d, os.path.basename(_f).split('__', 1)[1]))
                _seg = lambda pat: ','.join(sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True), key=lambda q: int(os.path.basename(q).split('-seg')[1][:2])))
                _args += ['--set', 'glmfq3c=hf=' + _tok['flash'] + '=' + _seg('flash_iq3xxs-seg*.gguf'), '--set', 'glm53q3=hf=' + _tok['glm53'] + '=' + _seg('glm53_iq3xxs-seg*.gguf')]
                _args += ['--bin-for', 'glmfq3c=' + _LR, '--bin-for', 'glm53q3=' + _LR]
            if 'kimi' in LL_FUSIONS:
                _ks = sorted(glob.glob('/kaggle/input/**/kimik3-iq2xxs-L*.gguf', recursive=True), key=lambda f: int(_re.search('-L(\\d+)-', os.path.basename(f)).group(1)))
                _sz = [os.path.getsize(f) / 2 ** 30 for f in _ks]
                _gr, _cur = ([], [])
                _fits = lambda c: len(c) == 1 or min((max(sum((_sz[j] for j in c[:k])), sum((_sz[j] for j in c[k:]))) for k in range(1, len(c)))) <= 11.5
                for _i in range(len(_ks)):
                    if _cur and (not _fits(_cur + [_i])):
                        _gr.append(_cur)
                        _cur = []
                    _cur.append(_i)
                _gr.append(_cur)
                _args += ['--set', 'kimiq2=gguf=' + glob.glob('/kaggle/input/**/kimi_prefix.txt', recursive=True)[0] + '=' + ','.join(('+'.join((_ks[j] for j in g)) for g in _gr))]
            _env = dict(os.environ, LD_LIBRARY_PATH=_L + ':/usr/local/cuda/lib64:' + os.environ.get('LD_LIBRARY_PATH', ''))
            _r = subprocess.run([sys.executable, '-u', '/kaggle/working/ll_member.py', COMP + '/test.csv', '/kaggle/working/blend.npy', _L, '/tmp/llw', '/kaggle/working/blend_ll.npy'] + _args + ['--budget', str(max(600, 31000 - (_tm.time() - _T0))), '--prefetch', '12'], env=_env)
            if os.path.exists('/kaggle/working/blend_ll.npy'):
                blend = np.load('/kaggle/working/blend_ll.npy')
            print('LL fusions: exit %d after %.0f s' % (_r.returncode, _tg.time() - _g0), flush=True)
        except Exception as _e:
            print('LL fusions skipped:', repr(_e)[:300], flush=True)
    if ATLAS_FUSION and _ATL is not None:
        try:
            if len(_ATL) == 6:
                blend, _ng, _nc, _n2g, _n2c = _atl_apply2(blend, _ATL[1], _ATL[2], _ATL[4], _ATL[5], _ATL[3], _ATL[0])
                print('ATLAS fusions applied: GPT rows', _ng, '(averaged', _n2g, ') Claude rows', _nc, '(averaged', _n2c, ')', flush=True)
                if _XM2 is not None:
                    blend, _nm = _atl_apply_gem(blend, _XM2, _ATL[3]['gemini'])
                    print('ATLAS Gemini fusion applied to', _nm, 'rows', flush=True)
            else:
                blend, _ng, _nc = _atl_apply(blend, _ATL[1], _ATL[2], _ATL[0])
                print('ATLAS fusions applied: GPT rows', _ng, 'Claude rows', _nc, flush=True)
        except Exception as _e:
            print('ATLAS fusion skipped:', repr(_e)[:300], flush=True)
    if TWIN_T > 0:
        from twin import twin_adjust
        blend = twin_adjust(blend, test['text'].tolist(), TWIN_TH, TWIN_T)
    if TWIN_LATE > 0 and _G is not None and (len(_G) == len(blend)):
        blend = _twin_late(np.asarray(blend), _G, TWIN_STEP, TWIN_CAP)
        print('late twin inside the test groups, step', TWIN_STEP, 'cap', TWIN_CAP, flush=True)
    if _Q27L is not None:
        _b0 = np.asarray(blend, dtype=np.float64)
        blend = _b0 + Q27L_W * _Q27L
        print('Q27 late fusion: weight %.2f, answers changed %d of %d' % (Q27L_W, int((blend.argmax(1) != _b0.argmax(1)).sum()), len(_b0)), flush=True)
    else:
        raise RuntimeError('strict entry: no 27B output at the late fusion')
    if SINKHORN > 0:
        _P = np.exp(blend - blend.max(1, keepdims=True))
        _P /= _P.sum(1, keepdims=True)
        _r = np.ones(_P.shape[1])
        for _ in range(100):
            _Q = _P * _r
            _Q /= _Q.sum(1, keepdims=True)
            _r *= len(_P) / _P.shape[1] / _Q.sum(0)
        blend = (1 - SINKHORN) * np.asarray(blend) + SINKHORN * np.log(_P * _r + 1e-30)
        print('sinkhorn', SINKHORN, flush=True)
    pred = np.asarray(blend).argmax(1)
    sub = pd.DataFrame({'id': test['id'], 'model': [LABELS[i] for i in pred]})
    assert sub['model'].isin(LABELS).all() and sub['id'].is_unique and (len(sub) == len(test))
    sub.to_parquet('/kaggle/working/submission.parquet', index=False)
    print(sub['model'].value_counts().to_dict(), 'weight sum', ws)
