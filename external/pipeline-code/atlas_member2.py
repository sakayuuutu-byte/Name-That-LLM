#!/usr/bin/env python3
# Scorer for the pool-trained ATLAS members (our implementation of the design in josephadamski91's public ATLAS
# bundle ntl-atlas-qwen3-8b-v1): the mean token log-likelihood of each passage under a few sources (a frozen causal LM,
# LoRA on q/k/v/o with a shared down projection A and one up projection B per source, and one learned prefix embedding per
# source). fp16 on the T4s, the LM split across the GPUs by parameter bytes.
#   python atlas_member.py <csv with a text column> <base dir> <stage1.safetensors> --job <rows .npy>:<s1,s2,...>:<out .npy>
#       [--job ...] [--budget seconds] [--chunk 256] [--max_len 512] [--bs 8] [--dtype fp16|bf16]
# Each job's rows are scored in the given order (priority first) in chunks, length-sorted inside a chunk; its out .npy
# ([len(rows), len(sources)] float32: mean log-prob of tokens 2..T under each source) is rewritten after every chunk with
# NaN for rows not scored yet, so a budget stop or a crash keeps what was done.
# Version 2: results stay on the GPU until the end of each chunk, so the two halves of the split model overlap instead of
# taking turns; --emb_cpu keeps the input embedding table in CPU memory (Qwen3-14B fp16 fits on 2x T4 only that way);
# --lchunk sets the logits chunk.
import argparse, math, os, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
P = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)

class Route:
    lab = None

    def set(self, s, n, devs):
        self.lab = {d: torch.full((n,), s, dtype=torch.long, device=d) for d in devs}

class SourceLinear(nn.Module):

    def __init__(self, base, n_src, rank, alpha, route):
        super().__init__()
        self.base, self.route, self.scaling = (base, route, alpha / rank)
        self.a = nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device, dtype=torch.float32), requires_grad=False)
        self.b = nn.Parameter(torch.zeros(n_src, base.out_features, rank, device=base.weight.device, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        y = self.base(x)
        h = F.linear(x.float(), self.a)
        bsel = self.b.index_select(0, self.route.lab[self.b.device])
        return y + (torch.bmm(h, bsel.transpose(1, 2)) * self.scaling).to(y.dtype)

def build(base, n_src, rank, alpha, dtype, emb_cpu=False):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from accelerate import init_empty_weights
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = 'right'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(base)
    ngpu = max(1, torch.cuda.device_count())
    with init_empty_weights():
        mm = AutoModelForCausalLM.from_config(cfg)
    emb = sum((p.numel() for p in mm.model.embed_tokens.parameters()))
    lay = [sum((p.numel() for p in l.parameters())) for l in mm.model.layers]
    head = 0 if cfg.tie_word_embeddings else sum((p.numel() for p in mm.lm_head.parameters()))
    del mm
    if emb_cpu:
        emb = 0
    assert not (emb_cpu and cfg.tie_word_embeddings), 'emb_cpu needs an untied output head'
    target = (emb + sum(lay) + head) / ngpu
    dmap = {'model.embed_tokens': 'cpu' if emb_cpu else 0, 'model.rotary_emb': 0}
    g, used = (0, emb)
    for i in range(cfg.num_hidden_layers):
        if used + lay[i] > target * 1.02 and g < ngpu - 1:
            g, used = (g + 1, 0)
        dmap[f'model.layers.{i}'] = g
        used += lay[i]
    dmap['model.norm'] = g
    dmap['lm_head'] = 0 if cfg.tie_word_embeddings else g
    P('layers per gpu', [sum((1 for k, v in dmap.items() if k.startswith('model.layers.') and v == j)) for j in range(ngpu)])
    lm = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, device_map=dmap if torch.cuda.is_available() else 'cpu', attn_implementation='sdpa')
    lm.requires_grad_(False)
    lm.config.use_cache = False
    lm.eval()
    route = Route()
    for name, m in [(n, m) for n, m in lm.named_modules() if n.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj') and isinstance(m, nn.Linear)]:
        parent, leaf = name.rsplit('.', 1)
        setattr(lm.get_submodule(parent), leaf, SourceLinear(m, n_src, rank, alpha, route))
    return (tok, lm, route)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('base')
    ap.add_argument('state')
    ap.add_argument('--job', action='append', required=True)
    ap.add_argument('--budget', type=float, default=0)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--dtype', default='fp16')
    ap.add_argument('--emb_cpu', action='store_true')
    ap.add_argument('--lchunk', type=int, default=64)
    ap.add_argument('--sync_each', action='store_true', help='v1 behaviour: wait for every pass')
    a = ap.parse_args()
    t0 = time.time()
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[a.dtype]
    texts = pd.read_csv(a.csv)['text'].astype(str).tolist()
    jobs = []
    for j in a.job:
        rp, ss, op = j.split(':')
        jobs.append((np.load(rp).astype(int), [int(x) for x in ss.split(',')], op))
    from safetensors.torch import load_file
    sd = load_file(a.state)
    n_src = sd['control'].shape[0]
    tok, lm, route = build(a.base, n_src, a.rank, a.alpha, dtype, a.emb_cpu)
    mods = dict(lm.named_modules())
    n_ab = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k == 'control':
                continue
            assert k.startswith('lm.') and k.rsplit('.', 1)[1] in ('a', 'b'), k
            mname, pname = k[3:].rsplit('.', 1)
            p = getattr(mods[mname], pname)
            assert p.shape == v.shape, (k, p.shape, v.shape)
            p.copy_(v.to(p.device))
            n_ab += 1
    assert n_ab == 2 * sum((1 for m in mods.values() if isinstance(m, SourceLinear))), n_ab
    emb_layer = lm.get_input_embeddings()
    if a.emb_cpu:
        import glob as _glob, json as _json
        from safetensors import safe_open
        ix = os.path.join(a.base, 'model.safetensors.index.json')
        shard = os.path.join(a.base, _json.load(open(ix))['weight_map']['model.embed_tokens.weight']) if os.path.exists(ix) else _glob.glob(os.path.join(a.base, '*.safetensors'))[0]
        with safe_open(shard, framework='pt') as fh:
            W = fh.get_tensor('model.embed_tokens.weight')
        W = W.to('cpu', dtype).contiguous()
        assert W.dim() == 2 and W.shape[0] >= len(tok), W.shape
        dev0 = next((m.b.device for m in mods.values() if isinstance(m, SourceLinear)))
        embed = lambda ids: F.embedding(ids, W).pin_memory().to(dev0, non_blocking=True)
        P(f'input embeddings on CPU: {tuple(W.shape)} {W.dtype}; first layer on {dev0}')
    else:
        dev0 = emb_layer.weight.device
        embed = lambda ids: emb_layer(ids.pin_memory().to(dev0, non_blocking=True))
    control = sd['control'].to(dev0)
    devs = sorted({m.b.device for m in mods.values() if isinstance(m, SourceLinear)}, key=str)
    mcache = {}
    if len(devs) > 1 and (not a.sync_each):
        from accelerate.hooks import remove_hook_from_module

        def mover(dev):

            def mv(t):
                if isinstance(t, torch.Tensor) and t.device != dev:
                    k = (id(t), dev)
                    if k not in mcache:
                        mcache[k] = (t, t.to(dev))
                    return mcache[k][1]
                if isinstance(t, (tuple, list)):
                    return type(t)((mv(u) for u in t))
                return t

            def pre(mod, args, kwargs):
                return (tuple((mv(x) for x in args)), {k: mv(v) for k, v in kwargs.items()})
            return pre
        nmv = 0
        for i, layer in enumerate(lm.model.layers):
            dv = next(layer.parameters()).device
            if dv != dev0:
                remove_hook_from_module(layer)
                layer.register_forward_pre_hook(mover(dv), with_kwargs=True)
                nmv += 1
        P(f'per-pass input mover on {nmv} layers away from {dev0}')
    head = lm.get_output_embeddings()
    hdev = head.weight.device
    P(f'state loaded: {n_ab} LoRA tensors, {n_src} sources ({a.dtype}); load took {time.time() - t0:.0f} s')
    stop = False
    npass = 0
    ts = time.time()
    for rows, srcs, op in jobs:
        out = np.full((len(rows), len(srcs)), np.nan, np.float32)
        np.save(op, out)
        enc = tok([texts[i] for i in rows], truncation=True, max_length=a.max_len)['input_ids']
        for c0 in range(0, len(rows), a.chunk):
            if a.budget and time.time() - t0 > a.budget:
                stop = True
                break
            ch = np.arange(c0, min(len(rows), c0 + a.chunk))
            ch = ch[np.argsort([len(enc[i]) for i in ch])]
            pend = []
            with torch.no_grad():
                for b0 in range(0, len(ch), a.bs):
                    idx = ch[b0:b0 + a.bs]
                    pk = tok.pad({'input_ids': [enc[i] for i in idx]}, padding=True, return_tensors='pt')
                    ids, m = (pk['input_ids'], pk['attention_mask'])
                    n = len(idx)
                    e = embed(ids)
                    v = m[:, 1:].float().pin_memory().to(hdev, non_blocking=True)
                    tgt = ids[:, 1:].contiguous().pin_memory().to(hdev, non_blocking=True)
                    m = m.pin_memory().to(dev0, non_blocking=True)
                    for j, s in enumerate(srcs):
                        route.set(s, n, devs)
                        mcache.clear()
                        x = torch.cat([control[s][None].expand(n, -1, -1).to(e.dtype), e], 1)
                        am = torch.cat([m.new_ones(n, 1), m], 1)
                        hid = lm.model(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state[:, 1:-1].to(hdev)
                        lp = []
                        for c in range(0, hid.shape[1], a.lchunk):
                            lg = head(hid[:, c:c + a.lchunk]).float()
                            lp.append(-F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[:, c:c + a.lchunk].reshape(-1), reduction='none').reshape(lg.shape[:2]))
                        lp = torch.cat(lp, 1)
                        pend.append((idx, j, (lp * v).sum(1) / v.sum(1).clamp_min(1)))
                        npass += n
                        if a.sync_each:
                            idx_, j_, r_ = pend.pop()
                            out[idx_, j_] = r_.cpu().numpy()
            for idx_, j_, r_ in pend:
                out[idx_, j_] = r_.cpu().numpy()
            np.save(op, out)
            P(f"{op.split('/')[-1]}: {min(len(rows), c0 + a.chunk)}/{len(rows)} rows | {npass} passes, {(time.time() - ts) / max(npass, 1):.3f} s a pass | {(time.time() - t0) / 60:.1f} min")
        if stop:
            P(f"budget of {a.budget:.0f} s reached: {op.split('/')[-1]} has {int(np.isfinite(out[:, 0]).sum())}/{len(rows)} rows")
            break
    if torch.cuda.is_available():
        P('peak GPU memory GiB, allocated / reserved:', [(round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2), round(torch.cuda.max_memory_reserved(d) / 2 ** 30, 2)) for d in range(torch.cuda.device_count())])
    P(f'ATLAS_MEMBER_DONE in {(time.time() - t0) / 60:.1f} min ({npass} passes)')
if __name__ == '__main__':
    main()
