#!/usr/bin/env python3
# Kaggle inference for the LoRA pooled-head readers (2x T4, fp16, no internet).
# For each member: build the truncated backbone from a Kaggle Model, attach the LoRA and head weights
# (siddhantrajhans/name-that-llm-solution-weights), score test.csv and write log-probabilities to
# /kaggle/working/lp_<member>.npy. Members run one after another; layers are split over the visible GPUs. A member that
# fails is skipped (its file is not written), so the blend falls back to the others.
# Members with 'set' in their args are group readers: a whole predicted prompt group in one input, every passage pooled
# over its own span, the group read forwards and backwards. Members with 'pair' in their args read a passage with its
# group as context. Other members read one passage at a time.
import json, os, sys, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']

class Clf(nn.Module):

    def __init__(self, bb, hidden, layers, n_cls=18):
        super().__init__()
        self.bb, self.layers = (bb, layers)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in layers])
        self.lw = nn.Parameter(torch.zeros(len(layers)))
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, n_cls)

    def forward(self, ids, mask):
        hs = self.bb(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        dev = self.head.weight.device
        m = mask.to(dev).clone()
        m[:, 0] = 0
        m = m.unsqueeze(-1).float()
        w = torch.softmax(self.lw.float(), 0)
        z = 0
        for i, l in enumerate(self.layers):
            p = (hs[l].to(dev).float() * m).sum(1) / m.sum(1).clamp(min=1)
            z = z + w[i] * self.norms[i](p)
        return self.head(z)

def run_member(name, base_path, state_path, args, texts, bs=16, mates=None, groups=None):
    bs = int(args.get('infer_bs', bs))
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_path)
    cfg = AutoConfig.from_pretrained(base_path)
    keep = args.get('keep') or cfg.num_hidden_layers
    cfg.num_hidden_layers = keep
    if getattr(cfg, 'layer_types', None):
        cfg.layer_types = cfg.layer_types[:keep]
    ngpu = torch.cuda.device_count()
    from accelerate import init_empty_weights
    with init_empty_weights():
        mm = AutoModel.from_config(cfg)
    emb = sum((p.numel() for p in mm.embed_tokens.parameters()))
    lay = [sum((p.numel() for p in l.parameters())) for l in mm.layers]
    del mm
    target = (emb + sum(lay)) / ngpu
    dmap = {'embed_tokens': 0, 'norm': ngpu - 1, 'rotary_emb': 0}
    g, used = (0, emb)
    for i in range(keep):
        if used + lay[i] > target * 1.02 and g < ngpu - 1:
            g, used = (g + 1, 0)
        dmap[f'layers.{i}'] = g
        used += lay[i]
    print(name, 'layers per gpu', [sum((1 for k, v in dmap.items() if k.startswith('layers.') and v == j)) for j in range(ngpu)], flush=True)
    bb = AutoModel.from_pretrained(base_path, config=cfg, torch_dtype=torch.float16, device_map=dmap)
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    if 'qwen3_5' in str(getattr(cfg, 'model_type', '')):
        targets += ['in_proj_qkv', 'in_proj_z', 'out_proj']
    lcfg = LoraConfig(r=args.get('r', 16), lora_alpha=2 * args.get('r', 16), lora_dropout=0.0, target_modules=targets)
    bb = get_peft_model(bb, lcfg)
    K = keep
    layers = sorted(set([max(1, round(K * f)) for f in (0.25, 0.4, 0.55, 0.7, 0.85)] + [K - 1]))
    model = Clf(bb, cfg.hidden_size, layers)
    hdev = torch.device(f'cuda:{ngpu - 1}') if torch.cuda.is_available() else torch.device('cpu')
    model.norms.to(hdev)
    model.head.to(hdev)
    model.lw.data = model.lw.data.to(hdev)
    sd = torch.load(state_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    lora_loaded = sum(('lora_' in k for k in sd))
    print(name, 'state keys', len(sd), 'lora', lora_loaded, 'unexpected', len(unexpected), flush=True)
    assert lora_loaded > 0 and (not unexpected), 'state dict mismatch'
    model.eval()
    dec = bb.base_model.model.layers
    dev0 = next(dec[0].parameters()).device
    devs = sorted({next(l.parameters()).device for l in dec} | {hdev}, key=str)
    mcache, pooled, cur = ({}, {}, {})
    if len(devs) > 1:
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

            def pre(mod, a, kw):
                for k in [k for k, v in pooled.items() if v.device != dev and dev == hdev]:
                    pooled[k] = pooled[k].to(dev)
                return (tuple((mv(x) for x in a)), {k: mv(v) for k, v in kw.items()})
            return pre
        for layer in dec:
            dv = next(layer.parameters()).device
            if dv != dev0:
                remove_hook_from_module(layer)
                layer.register_forward_pre_hook(mover(dv), with_kwargs=True)

    def pool_hook(l):

        def hook(mod, a, out):
            h = out[0] if isinstance(out, tuple) else out
            m = cur['m'][h.device]
            if cur.get('set'):
                pooled[l] = torch.bmm(m, h.float()) / m.sum(-1, keepdim=True).clamp(min=1)
            else:
                pooled[l] = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return hook
    for l in layers:
        dec[l - 1].register_forward_hook(pool_hook(l))
    max_len = args.get('max_len', 384)
    nb = 1 if args.get('bos', 0) and tok.bos_token_id is not None else 0
    enc = tok(texts, truncation=True, max_length=max_len - 1 - nb, add_special_tokens=False)['input_ids']
    eos = int(args['eos_id']) if args.get('eos_id') is not None else tok.eos_token_id
    print(name, 'eos id', eos, '(tokenizer says', tok.eos_token_id, ')', flush=True)
    pair = args.get('pair')
    pms = None
    if pair:
        assert nb == 0
        sep = [int(t) for t in pair['sep_ids']]
        cl = int(pair.get('ctx_len', 160))
        mt = int(pair.get('max_total', 704))
        mates = mates if mates is not None else [[] for _ in enc]
        assert len(mates) == len(enc)
        raw = enc
        enc, pms = ([], [])
        for i, e in enumerate(raw):
            head = [raw[int(c)][:cl] + sep for c in mates[i]]
            tail = e + [eos]
            while head and sum((len(h) for h in head)) + len(tail) > mt:
                head.pop(0)
            pre = [t for h in head for t in h]
            pm = [0] * len(pre) + [1] * len(tail)
            if not pre:
                pm[0] = 0
            enc.append(pre + tail)
            pms.append(pm)
        print(name, 'pair member: rows with mates', sum((1 for x in mates if len(x))), 'of', len(enc), '| mean tokens %.0f, max %d' % (np.mean([len(e) for e in enc]), max((len(e) for e in enc))), flush=True)
    else:
        enc = [[tok.bos_token_id] * nb + e + [eos] for e in enc]
    st = args.get('set')
    seqs = plan = None
    if st:
        assert nb == 0 and (not pair)
        sep = [int(t) for t in st['sep_ids']]
        mt = int(st.get('max_total_infer', 1536))
        passes = int(st.get('passes', 2))
        groups = groups if groups is not None else [[i] for i in range(len(enc))]
        assert sorted((int(i) for g in groups for i in g)) == list(range(len(enc))), 'the groups must hold every row exactly once'
        unit = enc
        chunks = []
        for g in groups:
            c_, tot = ([], 0)
            for i in g:
                add = len(unit[int(i)]) + (len(sep) if c_ else 0)
                if c_ and tot + add > mt:
                    chunks.append(c_)
                    c_, tot = ([], 0)
                    add = len(unit[int(i)])
                c_.append(int(i))
                tot += add
            if c_:
                chunks.append(c_)
        plan = [(c, 0) for c in chunks] + ([(c[::-1], 1) for c in chunks if len(c) > 1] if passes >= 2 else [])
        seqs = []
        for c, _ in plan:
            ids_, sp = ([], [])
            for k, i in enumerate(c):
                if k:
                    ids_ = ids_ + sep
                s0 = len(ids_)
                ids_ = ids_ + unit[i]
                sp.append((s0 + (1 if k == 0 else 0), len(ids_)))
            seqs.append((ids_, sp))
        n_rows = len(enc)
        enc = [q[0] for q in seqs]
        print(name, 'set member: groups', len(groups), '| chunks', len(chunks), 'of sizes', np.bincount([len(c) for c in chunks]).tolist()[1:], '| passes', passes, '| inputs', len(enc), '| mean tokens %.0f, max %d' % (np.mean([len(e) for e in enc]), max((len(e) for e in enc))), flush=True)
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(texts), len(LABELS)), np.float32)
    pend = []
    tb = int(args.get('infer_tok', 0)) or bs * max_len
    cuts = []
    s = 0
    while s < len(order):
        k = bs
        while k > 1 and k * len(enc[order[min(s + k, len(order)) - 1]]) > tb:
            k -= 1
        cuts.append((s, s + k))
        s += k
    with torch.no_grad():
        for s, e_ in cuts:
            b = order[s:e_]
            L = max((len(enc[j]) for j in b))
            ids = torch.full((len(b), L), tok.pad_token_id or tok.eos_token_id, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for r, j in enumerate(b):
                ids[r, :len(enc[j])] = torch.tensor(enc[j])
                mask[r, :len(enc[j])] = 1
            if seqs is not None:
                mp = torch.zeros((len(b), max((len(seqs[j][1]) for j in b)), L))
                for r, j in enumerate(b):
                    for k, (s0, e0) in enumerate(seqs[j][1]):
                        mp[r, k, s0:e0] = 1
                mp = mp.pin_memory()
                cur['set'] = True
            else:
                if pms is None:
                    mp = mask.clone()
                    mp[:, 0] = 0
                else:
                    mp = torch.zeros_like(mask)
                    for r, j in enumerate(b):
                        mp[r, :len(pms[j])] = torch.tensor(pms[j])
                mp = mp.unsqueeze(-1).float().pin_memory()
            cur['m'] = {d: mp.to(d, non_blocking=True) for d in devs}
            mcache.clear()
            pooled.clear()
            bb(input_ids=ids.pin_memory().to(dev0, non_blocking=True), attention_mask=mask.pin_memory().to(dev0, non_blocking=True))
            w = torch.softmax(model.lw.float(), 0)
            z = 0
            for i, l in enumerate(model.layers):
                z = z + w[i] * model.norms[i](pooled[l].to(hdev))
            pend.append((b, torch.log_softmax(model.head(z).float(), -1)))
    if seqs is None:
        for b, lp in pend:
            out[b] = lp.cpu().numpy()
    else:
        o = [np.zeros((n_rows, len(LABELS)), np.float32) for _ in range(2)]
        f = [np.full(n_rows, -1) for _ in range(2)]
        for b, lp in pend:
            lp = lp.cpu().numpy()
            for r, j in enumerate(b):
                c, ps = plan[j]
                for k, i in enumerate(c):
                    o[ps][i] = lp[r, k]
                    f[ps][i] = k
        assert (f[0] >= 0).all()
        no2 = f[1] < 0
        o[1][no2] = o[0][no2]
        f[1][no2] = f[0][no2]
        out = np.where((f[0] > f[1])[:, None], o[0], np.where((f[1] > f[0])[:, None], o[1], 0.5 * (o[0] + o[1]))).astype(np.float32)
    print(name, 'done in %.1f min' % ((time.time() - t0) / 60), flush=True)
    del model, bb
    torch.cuda.empty_cache()
    return out

def main():
    if sys.argv[1] == '--one':
        m = json.loads(sys.argv[2])
        src = sys.argv[3]
        probe = sys.argv[4] == '1'
        test = pd.read_csv(src)
        a = json.load(open(m['args']))
        if m.get('eos') is not None:
            a['eos_id'] = int(m['eos'])
        mates = None
        if a.get('pair'):
            mf = '/kaggle/working/mates_probe.json' if probe else '/kaggle/working/mates.json'
            if os.path.exists(mf):
                mates = json.load(open(mf))
                assert len(mates) == len(test), ('mates rows', len(mates), len(test))
            else:
                print(m['name'], 'pair member without a mates file: every row scored alone', flush=True)
        groups = None
        if a.get('set'):
            gf = '/kaggle/working/groups_probe.json' if probe else '/kaggle/working/groups.json'
            if m.get('passes') is not None:
                a['set']['passes'] = int(m['passes'])
            if os.path.exists(gf):
                groups = json.load(open(gf))
                assert sum((len(g) for g in groups)) == len(test), ('group rows', sum((len(g) for g in groups)), len(test))
            else:
                print(m['name'], 'set member without a groups file: every row scored alone', flush=True)
        lp = run_member(m['name'], m['base'], m['state'], a, test['text'].tolist(), bs=int(m.get('bs', 16)), mates=mates, groups=groups)
        np.save(f"/kaggle/working/lp_{m['name']}{('_probe' if probe else '')}.npy", lp)
        if probe and 'model' in test.columns:
            print('PROBE', m['name'], 'rows', len(test), 'accuracy %.3f' % float((np.array(LABELS)[lp.argmax(1)] == test['model'].values).mean()), flush=True)
        return
    probe = len(sys.argv) > 2
    _cd = [d for d in {__import__('os').path.dirname(p) for p in __import__('glob').glob('/kaggle/input/**/test.csv', recursive=True)} if __import__('os').path.exists(d + '/train.csv')]
    COMP = sorted(_cd, key=lambda d: ('name-that-llm' not in d, len(d)))[0] if _cd else '/kaggle/input/competitions/name-that-llm'
    src = sys.argv[2] if probe else COMP + '/test.csv'
    test = pd.read_csv(src)
    members = json.load(open(sys.argv[1]))
    import subprocess
    blend = 0
    wsum = 0
    for m in members:
        r = subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--one', json.dumps(m), src, '1' if probe else '0'])
        f = f"/kaggle/working/lp_{m['name']}{('_probe' if probe else '')}.npy"
        if r.returncode != 0 or not os.path.exists(f):
            print('MEMBER_FAILED', m['name'], 'returncode', r.returncode, flush=True)
            continue
        blend = blend + m.get('w', 1.0) * np.load(f)
        wsum += m.get('w', 1.0)
    if probe:
        return
    if wsum == 0:
        raise SystemExit('no member produced predictions')
    pred = np.asarray(blend).argmax(1)
    sub = pd.DataFrame({'id': test['id'], 'model': [LABELS[i] for i in pred]})
    assert sub['model'].isin(LABELS).all() and sub['id'].is_unique and (len(sub) == len(test))
    sub.to_parquet('/kaggle/working/submission.parquet', index=False)
    print(sub['model'].value_counts().to_dict())
if __name__ == '__main__':
    main()
