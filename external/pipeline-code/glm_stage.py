#!/usr/bin/env python3
# The GLM-5.3 int4 reader (glm_reader.py, public store rameshln/ntl-glm53-int4-store) as a likelihood and probe set for
# ll_member_k3.py (mode 'gint4'). Reads texts.tsv (<row>\t<escaped text>, rows in the order to score), scores every passage
# behind the GLM chat prefix (token ids in --prefix, a 29-token chat prefix) on both T4s (glm_reader.run_groups: passes over the
# 434 GB store, each serving one token group per GPU), and appends to out.tsv one line per row:
# <row>\t<log p per token>\t<expected log p>\t<variance of log p>. Rows are dealt into passes in file order, so a short budget
# drops the last rows; a pass starts only if the time left covers it, and the script always exits 0.
#   python glm_stage.py <texts.tsv> <out.tsv> --prefix <glm_prefix_ids.txt> [--budget S] [--max_tokens 512] [--group_tokens 100000]
import argparse, glob, json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glm_reader as gr

def unesc(t):
    out, i = ([], 0)
    while i < len(t):
        c = t[i]
        if c == '\\' and i + 1 < len(t):
            n = t[i + 1]
            out.append({'n': '\n', 't': '\t', 'r': '\r', '\\': '\\'}.get(n, '\\' + n))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('texts')
    ap.add_argument('out')
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--budget', type=float, default=0)
    ap.add_argument('--max_tokens', type=int, default=512)
    ap.add_argument('--group_tokens', type=int, default=100000)
    ap.add_argument('--pass_s', type=float, default=700)
    ap.add_argument('--pool_layers', default='', help='comma list of layers whose pooled states go to <out dir>/pooled.npz (the GLM probe)')
    ap.add_argument('--full_rows', type=int, default=-1, help='rows past the first N (file order) are read only up to the deepest pooled layer, for the probe (-1: every row in full)')
    ap.add_argument('--roots', default=os.environ.get('GLM_STORE_ROOTS', ''), help='comma list of store folders (default: the Kaggle inputs holding layer_*.safetensors)')
    ap.add_argument('--device', default=os.environ.get('GLM_STAGE_DEVICE', 'cuda'), help="'cuda' (every GPU, fp16) or 'cpu' (one group, fp32; tests)")
    ap.add_argument('--cols4', action='store_true', help="write score_stream --moments 2's columns (log p, H, E[log p^2], rank), rank as 0 for a top-1 token and 1 otherwise (the int4 GLM fusion)")
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if a.roots:
        roots = sorted(a.roots.split(','))
    else:
        fs = glob.glob('/kaggle/input/**/layer_0*.safetensors', recursive=True) + glob.glob('/kaggle/input/**/top.safetensors', recursive=True)
        roots = sorted({os.path.dirname(p) for p in fs if 'glm53-int4' in p or os.path.exists(os.path.join(os.path.dirname(p), 'ntl_store_part.json')) or os.path.exists(os.path.join(os.path.dirname(p), 'ntl_store.json'))})
    r0 = [r for r in roots if os.path.exists(os.path.join(r, 'config.json'))][0]
    cfg = gr.GCfg(json.load(open(os.path.join(r0, 'config.json'))))
    store = gr.Store(roots, threads=32, piece_mb=8)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(r0, 'tokenizer.json'))
    pre = [int(x) for x in open(a.prefix).read().split()]

    class _T:
        kind = 'hf'
    tok = _T()
    rows, seqs = ([], [])
    for line in open(a.texts, encoding='utf-8'):
        i, t = line.rstrip('\n').split('\t', 1)
        rows.append(i)
        seqs.append([pre[-1]] + tk.encode(unesc(t), add_special_tokens=False).ids[:a.max_tokens])
    if a.device == 'cpu':
        ndev, devs, dt = (1, ['cpu'], torch.float32)
    else:
        ndev = max(1, torch.cuda.device_count())
        devs, dt = ([f'cuda:{d}' for d in range(ndev)], torch.float16)
    PL = tuple((int(x) for x in a.pool_layers.split(',') if x))
    prow, pst = ([], {k: [] for k in PL})
    nfull = len(seqs) if a.full_rows < 0 or not PL else min(a.full_rows, len(seqs))
    cap = a.group_tokens * ndev
    lens = np.array([len(s) for s in seqs])
    passes = []
    for lo, hi, kind in ((0, nfull, 'full'), (nfull, len(seqs), 'probe')):
        cur, used = ([], 0)
        for j in range(lo, hi):
            if cur and used + lens[j] > cap:
                passes.append((kind, cur))
                cur, used = ([], 0)
            cur.append(j)
            used += lens[j]
        if cur:
            passes.append((kind, cur))
    print(f'glm_stage: {len(rows)} rows ({nfull} in full), {lens.sum()} tokens, {len(passes)} passes on {ndev} GPUs, tokenizer {tok.kind}, setup {time.time() - t0:.0f} s', flush=True)
    depth = max(PL) + 1 if PL else cfg.L
    pass_s = {'full': a.pass_s, 'probe': a.pass_s * depth / cfg.L}
    done = 0
    probed = False
    with open(a.out, 'w') as fo:
        for p, (kind, mem) in enumerate(passes):
            left = a.budget - (time.time() - t0) if a.budget else 1e+18
            if left < 1.1 * pass_s[kind]:
                print(f'glm_stage: stop before pass {p} ({kind}): {left:.0f} s left, a pass takes about {pass_s[kind]:.0f} s', flush=True)
                break
            load = np.zeros(ndev)
            members = [[] for _ in range(ndev)]
            for j in sorted(mem, key=lambda j: -lens[j]):
                d = int(np.argmin(load))
                members[d].append(j)
                load[d] += lens[j]
            tp = time.time()
            with torch.no_grad():
                outs = gr.run_groups(store, cfg, pre[:-1], [(devs[d], [seqs[j] for j in members[d]]) for d in range(ndev) if members[d]], chunk=16, sub=4, log=lambda s: print(s, flush=True), stats_every=8, pool_layers=PL, dtype=dt, layers=None if kind == 'full' else depth, final=kind == 'full')
            for o, mem_d in zip(outs, [m for m in members if m]):
                for k, j in enumerate(mem_d):
                    if PL:
                        prow.append(rows[j])
                        for L_ in PL:
                            pst[L_].append(o['pooled'][L_][k].numpy().astype(np.float16))
                    if kind != 'full':
                        continue
                    lp, en, m2 = (o['logp'][k], o['ent'][k], o['m2'][k])
                    var = np.maximum(m2 - en * en, 0.0)
                    if a.cols4:
                        t1 = o['top1'][k]
                        fo.write(f'{rows[j]}\t' + ' '.join(('%.5f' % v for v in lp)) + '\t' + ' '.join(('%.5f' % v for v in en)) + '\t' + ' '.join(('%.5f' % v for v in m2)) + '\t' + ' '.join(('0' if v > 0.5 else '1' for v in t1)) + '\n')
                    else:
                        fo.write(f'{rows[j]}\t' + ' '.join(('%.5f' % v for v in lp)) + '\t' + ' '.join(('%.5f' % -v for v in en)) + '\t' + ' '.join(('%.5f' % v for v in var)) + '\n')
            fo.flush()
            done += len(mem)
            pass_s[kind] = time.time() - tp
            if kind == 'full' and (not probed):
                pass_s['probe'] = pass_s['full'] * depth / cfg.L
            probed = probed or kind == 'probe'
            if PL:
                pz = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'pooled.npz')
                np.savez(pz + '.tmp.npz', rows=np.array(prow), **{f'pool_{L_}': np.stack(pst[L_]) for L_ in PL})
                os.replace(pz + '.tmp.npz', pz)
            print(f'glm_stage: pass {p} ({kind}) done in {pass_s[kind]:.0f} s, {done}/{len(rows)} rows', flush=True)
            del outs
            if a.device != 'cpu':
                torch.cuda.empty_cache()
    print(f'GLM_STAGE_DONE {done}/{len(rows)} rows in {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    main()
