#!/usr/bin/env python3
# Inference side of the likelihood fusions (each fitted on the train rows).
# Fusions apply in the order given, each on the output of the one before: GLM-5.3 and GLM-5.3-Flash on the rows whose
# blend top 3 holds a GLM label or claude-fable-5, then Kimi-K3 on the rows whose top 3 holds kimi-k3. Candidate rows come
# from the blend itself, as on train. Every feature set is scored once, on the union of the candidate rows of the fusions
# that use it (the Kimi fusion uses GLM-5.3 as its reference model):
#   hf    jinghengwu's GLM segments; the model's Hugging Face tokenizer behind the prefix ids stored in the fusion file
#   gguf  lianmatsuo's Kimi-K3 slice groups; tok_gguf (the GGUF's own vocabulary) behind a prefix file (kimi_prefix.txt)
#   kint3 / gint4  the layer-streamed Kimi-K3 INT3 and GLM-5.3 int4 readers (kimi_stage.py, glm_stage.py)
# A fusion file with a 'pb' block also reads the PB115 head (pbfeat.py; fitted once on the train features shipped beside the
# fusion file); its 3 columns follow the fusion's own stats. The per-token log-probs give each set's stats (mean, mean after
# tail_from tokens, p10; with moments, the same of log p minus its expectation under the model, and the mean expected log p);
# a fusion adds X W on the rows that have all its sets. A set that fails or runs past its time share drops its fusion; the
# others still apply.
import argparse, json, os, subprocess, sys, time
import numpy as np, pandas as pd
MOM = ('dz_mean', 'dz_tail_mean', 'dz_p10', 'fdg', 'ent_mean')

def stat_vals(cols, k0):
    x = np.array(cols[0] or [0.0])
    tail = lambda v: v[k0:].mean() if len(v) > k0 else v.mean()
    d = {'mean': x.mean(), 'tail_mean': tail(x), 'p10': np.percentile(x, 10)}
    if len(cols) == 3 and len(cols[1]) == len(cols[0]) > 0:
        m, v = (np.array(cols[1]), np.array(cols[2]))
        z = x - m
        d.update({'dz_mean': z.mean(), 'dz_tail_mean': tail(z), 'dz_p10': np.percentile(z, 10), 'fdg': z.sum() / np.sqrt(max(v.sum(), 1e-09)), 'ent_mean': m.mean()})
    return d

def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'blend', 'bin', 'scratch', 'out'):
        ap.add_argument(k)
    ap.add_argument('--fusion', action='append', default=[])
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--par', type=int, default=4)
    ap.add_argument('--ctx', type=int, default=1024)
    ap.add_argument('--prefetch', type=int, default=12)
    ap.add_argument('--bucket', type=int, default=0, help='score_stream --bucket: right-pad passages to a multiple of this many tokens so nearby lengths share a pack (0: off)')
    ap.add_argument('--time_scale', type=float, default=1.0, help="multiplies a set's sec_per_row time model (measured with --bucket)")
    ap.add_argument('--budget', type=float, default=0, help='seconds for all sets (0: no limit); a set past its share is killed and its fusion dropped')
    ap.add_argument('--probe', action='append', default=[], help='late probe .json (fit_probe_late.py): {set, layers, file, w, labels}; read after every fusion')
    ap.add_argument('--bin-for', action='append', default=[], help='<set>=<dir>: that set runs the score_stream and tok_gguf in <dir>')
    a = ap.parse_args()
    t0 = time.time()
    te = pd.read_csv(a.test)
    B = np.load(a.blend).astype(np.float64)
    cur = B.copy()
    sets = {}
    for s in a.set:
        name, mode, arg, segs = s.split('=', 3)
        sets[name] = (mode, arg, segs)
    bin_for = dict((b.split('=', 1) for b in a.bin_for))
    env_for = lambda s: dict(os.environ, LD_LIBRARY_PATH=bin_for[s] + ':' + os.environ.get('LD_LIBRARY_PATH', '')) if s in bin_for else None
    fus = [json.load(open(f)) for f in a.fusion]
    fdir = [os.path.dirname(os.path.abspath(f)) for f in a.fusion]
    pb_sets = {m for S in fus for blk in ('pb', 'kh') if S.get(blk) for m in S[blk]['sets']}
    raw = {}
    if pb_sets:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import pbfeat as PF
    size = {n: {'kint3': 1190000000000.0, 'gint4': 120000000000.0}[v[0]] if v[0] in ('kint3', 'gint4') else sum((os.path.getsize(p) for p in {q.split('@')[0] for g in v[2].split(',') for q in g.split('+')})) for n, v in sets.items()}
    os.makedirs(a.scratch, exist_ok=True)
    esc = lambda t: str(t).replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t').replace('\r', '\\r')
    cands = []
    for S in fus:
        L = S['labels']
        tgt = [L.index(t) for t in S['target']]
        cands.append(np.where(np.isin(np.argsort(-B, 1)[:, :S['topk']], tgt).any(1))[0])
        print(f"ll member: fusion {'+'.join(S['sets'])} has {len(cands[-1])} of {len(te)} candidate rows", flush=True)
    order = list(dict.fromkeys((s for S in fus for s in S['sets'] if s in sets)))
    users = {s: [k for k, S in enumerate(fus) if s in S['sets']] for s in order}
    feats, failed, done, applied = ({}, set(), set(), [False] * len(fus))
    kps = lambda s: [fus[k]['kp'] for k in users[s] if fus[k].get('kp') and fus[k]['kp'].get('set', 'kint3') == s]

    def apply_ready():
        for k, (S, cand) in enumerate(zip(fus, cands)):
            if applied[k]:
                continue
            if any((m in sets and m not in failed and (m not in done) for m in S['sets'])):
                return
            applied[k] = True
            if any((m not in sets or m in failed for m in S['sets'])) or not len(cand):
                print(f"ll member: fusion {'+'.join(S['sets'])} dropped", flush=True)
                continue
            try:
                ok_row = lambda i: all((i in feats.get(m, {}) and all((st in feats[m][i] for st in S['stats'])) for m in S['sets']))
                rows = np.array([i for i in cand if ok_row(i)], dtype=int)
                for blk in ('pb', 'kh'):
                    if S.get(blk):
                        rows = np.array([i for i in rows if all((i in raw.get(m, {}) for m in S[blk]['sets']))], dtype=int)
                if len(rows):
                    X = np.array([[feats[m][i][st] for m in S['sets'] for st in S['stats']] for i in rows])
                    if S.get('pb'):
                        pb = S['pb']
                        tp = time.time()
                        T = pd.read_parquet(os.path.join(fdir[k], pb['train_features']))
                        assert list(T.columns[:115]) == PF.NAMES, 'PB115 train feature order'
                        model = PF.head_fit(T[PF.NAMES].to_numpy(np.float64), T['label'].map({l: j for j, l in enumerate(S['labels'])}).to_numpy())
                        f_, g_ = pb['sets']
                        Xp = np.array([PF.features(raw[f_][i], raw[g_][i], len(str(te.text.iloc[i])), pb['max_tokens']) for i in rows])
                        if pb.get('nan_to_num'):
                            Xp = np.nan_to_num(Xp)
                        assert np.isfinite(Xp).all(), 'non-finite PB115 features'
                        X = np.hstack([X, PF.m3(PF.head_logp(model, Xp), S['labels'])])
                        print(f'll member: PB115 head fit on {len(T)} train rows, read {len(rows)} rows in {time.time() - tp:.0f} s', flush=True)
                    if S.get('kh'):
                        kh = S['kh']
                        tp = time.time()
                        T = pd.read_parquet(os.path.join(fdir[k], kh['train_features']))
                        assert list(T.columns[:len(PF.KNAMES)]) == PF.KNAMES, 'Kimi head train feature order'
                        yk = T['label'].map({l: j for j, l in enumerate(S['labels'])}).to_numpy()
                        kim = S['labels'].index('kimi-k3')
                        model = PF.head_fit(T[PF.KNAMES].to_numpy(np.float64), (yk == kim).astype(int) if kh['kind'] == 'bin' else yk)
                        k_, g_ = kh['sets']
                        Xh = np.array([PF.kimi_features(raw[k_][i], raw[g_][i], len(str(te.text.iloc[i])), kh['max_tokens']) for i in rows])
                        assert np.isfinite(Xh).all(), 'non-finite Kimi head features'
                        X = np.hstack([X, PF.kimi_logodds(model, Xh, kh['kind'], kim)[:, None]])
                        print(f'll member: Kimi head fit on {len(T)} train rows, read {len(rows)} rows in {time.time() - tp:.0f} s', flush=True)
                    X = (X - np.array(S['mean'])) / np.array(S['scale'])
                    D = X @ np.array(S['W'])
                    assert np.isfinite(D).all(), 'non-finite fusion offsets'
                    before = cur[rows].argmax(1)
                    cur[rows] = cur[rows] + D
                    print(f"ll member: {'+'.join(S['sets'])} applied to {len(rows)} rows, {int((cur[rows].argmax(1) != before).sum())} labels changed", flush=True)
                if S.get('kp'):
                    kp = S['kp']
                    P = np.load(os.path.join(fdir[k], kp['file']))
                    Z = np.load(os.path.join(a.scratch, kp.get('set', 'kint3'), 'pooled.npz'))
                    pr = Z['rows'].astype(int)
                    X = np.hstack([Z[f'pool_{L_}'].astype(np.float64) for L_ in kp['layers']])
                    X = ((X - P['mu']) / P['sd'] - P['pmean']) @ P['comps'].T
                    lg = X @ P['coef'].T + P['icpt']
                    lp = lg - lg.max(1, keepdims=True)
                    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
                    assert np.isfinite(lp).all(), 'non-finite Kimi probe'
                    before = cur[pr].argmax(1)
                    cur[pr] = cur[pr] + kp['w'] * lp
                    print(f"ll member: Kimi probe (layers {kp['layers']}, w {kp['w']}) on {len(pr)} rows, {int((cur[pr].argmax(1) != before).sum())} labels changed", flush=True)
                np.save(a.out, cur)
            except Exception as e:
                print(f"ll member: fusion {'+'.join(S['sets'])} failed to apply: {e!r}"[:300], flush=True)

    def score_set(s):
        S0 = fus[users[s][0]]
        assert len({fus[k]['tail_from'] for k in users[s]}) == 1, s
        rows_s = np.unique(np.concatenate([cands[k] for k in users[s]]))
        mx = max((fus[k].get('max_tokens') or 512 for k in users[s]))
        stats_s = set((st for k in users[s] for st in fus[k]['stats']))
        if a.budget and S0.get('sec_per_row'):
            left = a.budget - (time.time() - t0)
            n_ok = int((left - S0.get('sec_fixed', 0) - 300) / (S0['sec_per_row'] * a.time_scale))
            if n_ok < 30:
                print(f'll member: set {s} skipped, {left:.0f} s left', flush=True)
                return False
            if n_ok < len(rows_s):
                tg = [S0['labels'].index(t) for t in S0['target']]
                Bs = B[rows_s]
                mg = np.abs(Bs[:, tg].max(1) - np.delete(Bs, tg, 1).max(1))
                rows_s = np.sort(rows_s[np.argsort(mg, kind='stable')[:n_ok]])
                print(f'll member: set {s} trimmed to {n_ok} rows for the {left:.0f} s left (nearest a label change first)', flush=True)
        if not len(rows_s):
            return False
        print(f'll member: set {s} on {len(rows_s)} rows', flush=True)
        mode, arg, segs = sets[s]
        w = f'{a.scratch}/{s}'
        os.makedirs(w, exist_ok=True)
        fin, fout = (f'{w}/in.tsv', f'{w}/out.tsv')
        if mode == 'hf':
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(arg)
            pre = S0['prefix'][s]
            tpl = S0.get('prefix_template', {}).get(s)
            with open(fin, 'w') as f:
                for i in rows_s:
                    txt = str(te.text.iloc[i])
                    t = tok(txt, add_special_tokens=False)['input_ids'][:mx]
                    p = tok(tpl.format(n=len(txt.split())), add_special_tokens=False)['input_ids'] if tpl else pre
                    f.write(f'{i}\t{len(p)}\t' + ' '.join(map(str, p + t)) + '\n')
        elif mode in ('kint3', 'gint4'):
            tg = [S0['labels'].index(t) for t in S0['target']]
            Bs = B[rows_s]
            mg = np.abs(Bs[:, tg].max(1) - np.delete(Bs, tg, 1).max(1))
            rows_k = rows_s[np.argsort(mg, kind='stable')]
            if kps(s):
                rest = np.setdiff1d(np.arange(len(te)), rows_s)
                Br = np.sort(B[rest], 1)
                rest = rest[np.argsort(Br[:, -1] - Br[:, -2], kind='stable')]
                cov = min((float(p.get('cover', 1.0)) for p in kps(s)))
                rest = rest[:int(round(cov * len(rest)))]
                print(f'll member: Kimi probe on the {len(rows_s)} candidate rows and the closest {len(rest)} of the rest (cover {cov})', flush=True)
                rows_k = np.concatenate([rows_k, rest])
            with open(f'{w}/texts.tsv', 'w') as f:
                for i in rows_k:
                    f.write(f'{i}\t{esc(te.text.iloc[i])}\n')
        else:
            with open(f'{w}/texts.tsv', 'w') as f:
                for i in rows_s:
                    f.write(f'{i}\t{esc(te.text.iloc[i])}\n')
            first = segs.split(',')[0].split('+')[0]
            r = subprocess.run([f'{bin_for.get(s, a.bin)}/tok_gguf', first, arg, f'{w}/texts.tsv', fin, '--max', str(mx)], capture_output=True, text=True, env=env_for(s))
            print(f'll member: {s} tok_gguf exit {r.returncode}', r.stderr.strip().splitlines()[-1:] if r.stderr else '', flush=True)
            if r.returncode != 0:
                return False
        t1 = time.time()
        share = None
        if a.budget:
            left = a.budget - (t1 - t0)
            timed = lambda m: bool(fus[users[m][0]].get('sec_per_row'))
            later = [m for m in order[order.index(s):] if not timed(m)]
            share = max(60.0, left - 60) if timed(s) else max(60.0, left * size[s] / sum((size[m] for m in later)))
        mom = ['--moments', '2'] if s in pb_sets else ['--moments', '1'] if stats_s & set(MOM) else []
        if mode in ('kint3', 'gint4'):
            try:
                cmd = [sys.executable, os.path.join(segs, 'kimi_stage.py' if mode == 'kint3' else 'glm_stage.py'), f'{w}/texts.tsv', fout, '--prefix', arg, '--max_tokens', str(mx)]
                kp = kps(s)
                if mode == 'gint4':
                    cmd += ['--cols4']
                if kp:
                    cmd += ['--pool_layers', ','.join((str(L_) for L_ in kp[0]['layers'])), '--full_rows', str(len(rows_s))]
                if share:
                    cmd += ['--budget', str(max(60.0, share - 180))]
                r = subprocess.run(cmd, timeout=share)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                print(f'll member: {s} past its {share:.0f} s share; keeping the passes it finished', flush=True)
                rc = 0
            print(f'll member: {s} kimi_stage exit {rc} in {time.time() - t1:.0f} s', flush=True)
            if not os.path.exists(fout) or os.path.getsize(fout) == 0:
                return False
        else:
            try:
                ctx_s, par_s, bk_s = (int(S0.get('ctx', a.ctx)), int(S0.get('par', a.par)), int(S0.get('bucket', a.bucket)))
                hr = ['--headroom', str(S0['headroom'])] if S0.get('headroom') else []
                r = subprocess.run([f'{bin_for.get(s, a.bin)}/score_stream', segs, fin, fout, w, '--ctx', str(ctx_s), '--par', str(par_s), '--prefetch', str(a.prefetch)] + mom + hr + (['--bucket', str(bk_s)] if bk_s else []), timeout=share, env=env_for(s))
            except subprocess.TimeoutExpired:
                print(f'll member: {s} past its {share:.0f} s share', flush=True)
                return False
            print(f'll member: {s} score_stream exit {r.returncode} in {time.time() - t1:.0f} s', flush=True)
            if r.returncode != 0 or not os.path.exists(fout):
                return False
        for line in open(fout):
            try:
                i, *c = line.rstrip('\n').split('\t')
                cols = [[float(z) for z in v.split()] for v in c]
                assert c and len({len(x) for x in cols}) == 1
            except Exception:
                continue
            feats.setdefault(s, {})[int(i)] = stat_vals(cols[:1] if len(cols) == 4 else cols, S0['tail_from'])
            if s in pb_sets and len(cols) == 4 and (len({len(x) for x in cols}) == 1) and cols[0]:
                raw.setdefault(s, {})[int(i)] = np.array(cols, dtype=np.float64).T
        return True
    for s in order:
        try:
            ok = score_set(s)
        except Exception as e:
            print(f'll member: set {s} failed: {e!r}'[:300], flush=True)
            ok = False
        (done if ok else failed).add(s)
        apply_ready()
    apply_ready()
    for pj in a.probe:
        try:
            pr = json.load(open(pj))
            s = pr['set']
            mode, arg, segs = sets[s]
            w = f'{a.scratch}/{s}'
            os.makedirs(w, exist_ok=True)
            if fus and pr.get('labels'):
                assert pr['labels'] == fus[0]['labels'], 'probe label order differs from the fusions'
            pz = os.path.join(w, 'pooled.npz')
            if not os.path.exists(pz) or not all((f'pool_{L_}' in np.load(pz).files for L_ in pr['layers'])):
                Bs = np.sort(cur, 1)
                order_ = np.argsort(Bs[:, -1] - Bs[:, -2], kind='stable')
                with open(f'{w}/texts.tsv', 'w') as f:
                    for i in order_:
                        f.write(f'{i}\t{esc(te.text.iloc[i])}\n')
                left = a.budget - (time.time() - t0) if a.budget else 0
                cmd = [sys.executable, os.path.join(segs, 'kimi_stage.py' if mode == 'kint3' else 'glm_stage.py'), f'{w}/texts.tsv', f'{w}/out.tsv', '--prefix', arg, '--max_tokens', str(pr.get('max_tokens', 512)), '--pool_layers', ','.join((str(L_) for L_ in pr['layers'])), '--full_rows', '0']
                if a.budget:
                    cmd += ['--budget', str(max(60.0, left - 240))]
                t1 = time.time()
                try:
                    rc = subprocess.run(cmd, timeout=max(60.0, left - 120) if a.budget else None).returncode
                except subprocess.TimeoutExpired:
                    rc = 0
                    print(f'll member: probe set {s} past its time; keeping the passes it finished', flush=True)
                print(f'll member: probe set {s} stage exit {rc} in {time.time() - t1:.0f} s', flush=True)
            P = np.load(os.path.join(os.path.dirname(os.path.abspath(pj)), pr['file']))
            Z = np.load(pz)
            rws = Z['rows'].astype(int)
            X = np.hstack([Z[f'pool_{L_}'].astype(np.float64) for L_ in pr['layers']])
            X = ((X - P['mu']) / P['sd'] - P['pmean']) @ P['comps'].T
            lg = X @ P['coef'].T + P['icpt']
            lp = lg - lg.max(1, keepdims=True)
            lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
            assert np.isfinite(lp).all(), 'non-finite late probe'
            before = cur[rws].argmax(1)
            cur[rws] = cur[rws] + pr['w'] * lp
            np.save(a.out, cur)
            print(f"ll member: late probe {s} (layers {pr['layers']}, w {pr['w']}) on {len(rws)} rows, {int((cur[rws].argmax(1) != before).sum())} labels changed", flush=True)
        except Exception as e:
            print(f'll member: late probe {pj} failed: {e!r}'[:300], flush=True)
    np.save(a.out, cur)
    print('LL_MEMBER_DONE', f'{time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    main()
