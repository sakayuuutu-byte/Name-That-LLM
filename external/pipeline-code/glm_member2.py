#!/usr/bin/env python3
# GLM likelihood fusion through the llama.cpp scorer, used by earlier entries (the final entry uses ll_member.py).
# Candidate rows are the test passages whose blend top-k holds glm-5.3, glm-5.3-flash or claude-fable-5. Each is scored
# under GLM-5.3-Flash and under GLM-5.3 behind the chat prefix stored in the fusion file; the per-token log-probs give
# 3 features per model (mean, mean after 16 tokens, p10), and the fused log-probs are B + X W on those rows. A row
# missing either model's features keeps the blend.
#   python glm_member2.py <test csv> <blend .npy> <fusion .json> <score_stream binary> <scratch dir> <out .npy>
#       --model glmfq3c=<tokenizer dir>=<seg0.gguf,seg1.gguf,...> --model glm53q3=<tokenizer dir>=<segs>
import argparse, os, subprocess, time
import numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'blend', 'fusion', 'binary', 'scratch', 'out'):
        ap.add_argument(k)
    ap.add_argument('--model', action='append', default=[], help='<set name>=<tokenizer dir>=<comma list of segments>')
    ap.add_argument('--max_text_tokens', type=int, default=512)
    ap.add_argument('--par', type=int, default=4)
    ap.add_argument('--ctx', type=int, default=1024)
    ap.add_argument('--budget', type=float, default=0, help='seconds for all models (0: no limit); a model run past its share is killed and the blend kept')
    a = ap.parse_args()
    import json
    t0 = time.time()
    S = json.load(open(a.fusion))
    L = S['labels']
    te = pd.read_csv(a.test)
    B = np.load(a.blend).astype(np.float64)
    tgt = [L.index(t) for t in S['target']]
    cand = np.where(np.isin(np.argsort(-B, 1)[:, :S['topk']], tgt).any(1))[0]
    print(f'glm member: {len(cand)} of {len(te)} candidate rows', flush=True)
    out = B.copy()
    feats = {}
    models = {m.split('=', 2)[0]: m.split('=', 2)[1:] for m in a.model}
    os.makedirs(a.scratch, exist_ok=True)
    for s in S['sets']:
        if not len(cand) or s not in models:
            continue
        tok_dir, segs = models[s]
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_dir)
        pre = S['prefix'][s]
        fin, fout = (f'{a.scratch}/{s}_in.tsv', f'{a.scratch}/{s}_out.tsv')
        with open(fin, 'w') as f:
            for i in cand:
                t = tok(str(te.text.iloc[i]), add_special_tokens=False)['input_ids'][:a.max_text_tokens]
                f.write(f'{i}\t{len(pre)}\t' + ' '.join(map(str, pre + t)) + '\n')
        t1 = time.time()
        share = None
        if a.budget:
            size = {m: sum((os.path.getsize(g) for g in models[m][1].split(','))) for m in S['sets'] if m in models}
            later = [m for m in S['sets'][S['sets'].index(s):] if m in size]
            share = max(60.0, (a.budget - (t1 - t0)) * size[s] / sum((size[m] for m in later)))
        try:
            r = subprocess.run([a.binary, segs, fin, fout, a.scratch, '--ctx', str(a.ctx), '--par', str(a.par)], timeout=share)
        except subprocess.TimeoutExpired:
            print(f'glm member: {s} past its {share:.0f} s share, blend kept', flush=True)
            break
        print(f'glm member: {s} score_stream exit {r.returncode} in {time.time() - t1:.0f} s', flush=True)
        if r.returncode != 0 or not os.path.exists(fout):
            continue
        k0 = S['tail_from']
        for line in open(fout):
            i, v = line.rstrip('\n').split('\t')
            x = np.array([float(z) for z in v.split()] or [0.0])
            feats.setdefault(int(i), {})[s] = [x.mean(), x[k0:].mean() if len(x) > k0 else x.mean(), np.percentile(x, 10)]
    rows = np.array([i for i in cand if all((s in feats.get(i, {}) for s in S['sets']))], dtype=int)
    if len(rows):
        X = np.array([[v for s in S['sets'] for v in feats[i][s]] for i in rows])
        X = (X - np.array(S['mean'])) / np.array(S['scale'])
        out[rows] = B[rows] + X @ np.array(S['W'])
        changed = int((out[rows].argmax(1) != B[rows].argmax(1)).sum())
        print(f'glm member: fusion applied to {len(rows)} rows, {changed} labels changed', flush=True)
    np.save(a.out, out)
    print('GLM_MEMBER_DONE', f'{time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    main()
