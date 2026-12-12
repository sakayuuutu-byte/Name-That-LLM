#!/usr/bin/env python3
# The single-passage reader inference of infer_lora.py plus a 4-bit base: a member with "quant": "nf4" in its args
# loads its backbone through bitsandbytes (NF4, fp16 compute), so the full-depth Qwen3.8-27B late reader fits on the two
# T4s. Other members run as in infer_lora.py.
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

def run_member(name, base_path, state_path, args, texts, bs=16):
    bs = int(args.get('infer_bs', bs))
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    if args.get('stage'):
        import shutil
        try:
            dst = '/kaggle/temp/base_' + name
            os.makedirs(dst, exist_ok=True)
            fs = [f for f in os.listdir(base_path) if os.path.isfile(os.path.join(base_path, f))]
            tot = sum((os.path.getsize(os.path.join(base_path, f)) for f in fs))
            if shutil.disk_usage(dst).free > tot + 3 * 2 ** 30:
                for f in fs:
                    if not (os.path.exists(os.path.join(dst, f)) and os.path.getsize(os.path.join(dst, f)) == os.path.getsize(os.path.join(base_path, f))):
                        with open(os.path.join(base_path, f), 'rb') as r_, open(os.path.join(dst, f), 'wb') as w_:
                            shutil.copyfileobj(r_, w_, 64 * 2 ** 20)
                print(name, 'base staged to local disk: %.1f GiB in %.0f s' % (tot / 2 ** 30, time.time() - t0), flush=True)
                base_path = dst
            else:
                print(name, 'not enough local disk to stage the base, loading from the mount', flush=True)
        except Exception as e:
            print(name, 'staging failed, loading from the mount:', repr(e)[:200], flush=True)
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
    quant = args.get('quant', '')
    if quant:
        emb, lay = (emb * 2.0, [v * 0.56 for v in lay])
    target = (emb + sum(lay)) / ngpu
    dmap = {'embed_tokens': 0, 'norm': ngpu - 1, 'rotary_emb': 0}
    g, used = (0, emb)
    for i in range(keep):
        if used + lay[i] > target * 1.02 and g < ngpu - 1:
            g, used = (g + 1, 0)
        dmap[f'layers.{i}'] = g
        used += lay[i]
    print(name, 'layers per gpu', [sum((1 for k, v in dmap.items() if k.startswith('layers.') and v == j)) for j in range(ngpu)], flush=True)
    qkw = {}
    if quant:
        from transformers import BitsAndBytesConfig
        assert quant == 'nf4', quant
        qkw = {'quantization_config': BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)}
    bb = AutoModel.from_pretrained(base_path, config=cfg, torch_dtype=torch.float16, device_map=dmap, **qkw)
    print(name, 'loaded in %.0f s' % (time.time() - t0), '| GPU memory', [round(torch.cuda.memory_allocated(i) / 2 ** 30, 1) for i in range(ngpu)], flush=True)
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
    if state_path:
        sd = torch.load(state_path, map_location='cpu')
        missing, unexpected = model.load_state_dict(sd, strict=False)
        lora_loaded = sum(('lora_' in k for k in sd))
        print(name, 'state keys', len(sd), 'lora', lora_loaded, 'unexpected', len(unexpected), flush=True)
        assert lora_loaded > 0 and (not unexpected), 'state dict mismatch'
    else:
        print(name, 'no state file: untrained LoRA and head (a timing run)', flush=True)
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
            pooled[l] = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
        return hook
    for l in layers:
        dec[l - 1].register_forward_hook(pool_hook(l))
    max_len = args.get('max_len', 384)
    nb = 1 if args.get('bos', 0) and tok.bos_token_id is not None else 0
    enc = tok(texts, truncation=True, max_length=max_len - 1 - nb, add_special_tokens=False)['input_ids']
    eos = int(args['eos_id']) if args.get('eos_id') is not None else tok.eos_token_id
    print(name, 'eos id', eos, '(tokenizer says', tok.eos_token_id, ')', flush=True)
    enc = [[tok.bos_token_id] * nb + e + [eos] for e in enc]
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(texts), len(LABELS)), np.float32)
    pend = []

    def score(b):
        L = max((len(enc[j]) for j in b))
        ids = torch.full((len(b), L), tok.pad_token_id or tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            ids[r, :len(enc[j])] = torch.tensor(enc[j])
            mask[r, :len(enc[j])] = 1
        mp = mask.clone()
        mp[:, 0] = 0
        mp = mp.unsqueeze(-1).float().pin_memory()
        cur['m'] = {d: mp.to(d, non_blocking=True) for d in devs}
        mcache.clear()
        pooled.clear()
        bb(input_ids=ids.pin_memory().to(dev0, non_blocking=True), attention_mask=mask.pin_memory().to(dev0, non_blocking=True))
        w = torch.softmax(model.lw.float(), 0)
        z = 0
        for i, l in enumerate(model.layers):
            z = z + w[i] * model.norms[i](pooled[l].to(hdev))
        return torch.log_softmax(model.head(z).float(), -1)

    def score_safe(b):
        try:
            return [(b, score(b))]
        except torch.OutOfMemoryError:
            if len(b) == 1:
                raise
            mcache.clear()
            pooled.clear()
            torch.cuda.empty_cache()
            print(name, 'out of memory at batch size', len(b), '-> two halves', flush=True)
            h = len(b) // 2
            return score_safe(b[:h]) + score_safe(b[h:])
    with torch.no_grad():
        for s in range(0, len(order), bs):
            pend += score_safe(order[s:s + bs])
    for b, lp in pend:
        out[b] = lp.cpu().numpy()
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
        lp = run_member(m['name'], m['base'], m['state'], a, test['text'].tolist(), bs=int(m.get('bs', 16)))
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
