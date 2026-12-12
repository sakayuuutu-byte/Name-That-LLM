#!/usr/bin/env python3
# Layer-streamed PyTorch reader for GLM-5.3 from the public int4 g64 layer store rameshln/ntl-glm53-int4-store
# (one safetensors file per decoder layer; routed experts as asymmetric round-to-nearest int4 in groups of 64 along the
# input dimension, two codes a byte, fp16 scale, uint8 zero point, keys ending in ::q, ::scale, ::zp; router fp32; the rest
# fp16; top.safetensors holds the embeddings, final norm and LM head). Every passage runs behind a fixed chat prefix
# (computed once a layer and cached), each layer's weights stream from disk while the GPUs work, and the output is per-token
# log-probs (entropy, second moment, rank-1 flags) plus pooled hidden states.
# The math follows transformers' modeling_glm_moe_dsa.py (Apache-2.0): DeepSeek-V3 MLA with q LoRA, interleaved RoPE on the
# 64 rope dims, softmax scale qk_head_dim^-0.5, q_a/kv_a norms at eps 1e-6, layer norms at rms_norm_eps; sigmoid router with
# the score-correction bias for the choice only, top 8 renormalised and scaled by 2.5; SiLU MLPs; one shared expert. The DSA
# indexer keeps the top 2,048 keys a query, so for prefix plus passage under 2,048 tokens every causal key is kept and
# attention is dense; the indexer weights are not read.
import os, json, struct, math, time, threading, queue
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
GDT = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'U8': torch.uint8, 'I8': torch.int8, 'I32': torch.int32, 'I64': torch.int64}

class GCfg:

    def __init__(self, c):
        c = c.get('text_config', c)
        self.H = c['hidden_size']
        self.L = c['num_hidden_layers']
        self.E = c['n_routed_experts']
        self.topk = c['num_experts_per_tok']
        self.mi = c['moe_intermediate_size']
        self.inter = c['intermediate_size']
        self.nh = c['num_attention_heads']
        self.qlr = c['q_lora_rank']
        self.kvlr = c['kv_lora_rank']
        self.nope = c['qk_nope_head_dim']
        self.rope = c['qk_rope_head_dim']
        self.vhd = c['v_head_dim']
        self.eps = c['rms_norm_eps']
        self.rsf = c['routed_scaling_factor']
        self.renorm = c['norm_topk_prob']
        rp = c.get('rope_parameters') or {}
        self.theta = rp.get('rope_theta', c.get('rope_theta', 10000.0))
        nd = c.get('first_k_dense_replace', 1)
        self.mlp_types = c.get('mlp_layer_types') or ['dense'] * nd + ['sparse'] * (self.L - nd)
        self.vocab = c['vocab_size']
        self.n_shared = c.get('n_shared_experts', 1)
        assert c.get('n_group', 1) == 1 and c.get('topk_group', 1) == 1, 'grouped routing not implemented'
        assert c.get('scoring_func', 'sigmoid') == 'sigmoid'
        self.index_topk = c.get('index_topk', 1 << 30)

    def is_moe(self, i):
        return self.mlp_types[i] == 'sparse'

class Store:

    def __init__(self, roots, threads=32, piece_mb=8):
        self.loc = {}
        for r in roots:
            for f in sorted(os.listdir(r)):
                if not f.endswith('.safetensors'):
                    continue
                p = os.path.join(r, f)
                with open(p, 'rb') as fh:
                    n = struct.unpack('<Q', fh.read(8))[0]
                    h = json.loads(fh.read(n))
                stem = f[:-len('.safetensors')]
                for k, v in h.items():
                    if k == '__metadata__':
                        continue
                    a, b = v['data_offsets']
                    self.loc[self.key(stem, k)] = (p, v['dtype'], v['shape'], 8 + n + a, b - a)
        self.fds = {}
        self.pool = ThreadPoolExecutor(threads)
        self.piece = piece_mb << 20
        self.lock = threading.Lock()
        self.bytes = 0
        self.secs = 0.0

    @staticmethod
    def key(stem, k):
        if stem.startswith('layer_'):
            return f'{PFX}layers.{int(stem[6:])}.{k}'
        if stem == 'top':
            return k if k.startswith('lm_head') else PFX + k
        return k

    def _fd(self, p):
        with self.lock:
            if p not in self.fds:
                self.fds[p] = os.open(p, os.O_RDONLY)
            return self.fds[p]

    def get_many(self, items):
        t0 = time.time()
        jobs = []
        outs = {}
        for it in items:
            name, rows = (it, None) if isinstance(it, str) else it
            p, dt, shape, off, nb = self.loc[name]
            shape = list(shape)
            if rows is not None:
                per = nb // shape[0]
                off += rows[0] * per
                nb = (rows[1] - rows[0]) * per
                shape[0] = rows[1] - rows[0]
            buf = np.empty(nb, np.uint8)
            outs[name] = (buf, dt, shape)
            fd = self._fd(p)
            mv = memoryview(buf)
            jobs += [(fd, mv, a, min(nb, a + self.piece), off, p) for a in range(0, nb, self.piece)]

        def job(j):
            fd, mv, a, b, off, p = j
            got = a
            while got < b:
                k = os.preadv(fd, [mv[got:b]], off + got)
                if k <= 0:
                    raise IOError('short read %s at %d' % (p, off + got))
                got += k
        list(self.pool.map(job, jobs))
        self.secs += time.time() - t0
        self.bytes += sum((o[0].nbytes for o in outs.values()))
        return {nm: torch.from_numpy(b).view(GDT[dt]).reshape(sh) for nm, (b, dt, sh) in outs.items()}

    def names(self, prefix):
        return sorted((k for k in self.loc if k.startswith(prefix)))

class Prefetch:

    def __init__(self, store, plan, depth=3):
        self.q = queue.Queue(maxsize=depth)
        self.store = store
        self.plan = plan
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        self.wait = 0.0

    def _run(self):
        try:
            for key, names in self.plan:
                self.q.put((key, self.store.get_many(names)))
        except Exception as e:
            self.q.put(('ERROR', e))

    def get(self, key):
        t0 = time.time()
        k, d = self.q.get()
        self.wait += time.time() - t0
        if k == 'ERROR':
            raise d
        assert k == key, (k, key)
        return d
PFX = 'model.'

def lp(i):
    return f'{PFX}layers.{i}.'
EXP = ('gate_up_proj::q', 'gate_up_proj::scale', 'gate_up_proj::zp', 'down_proj::q', 'down_proj::scale', 'down_proj::zp')

def layer_plan(store, cfg, i, chunk):
    pre = lp(i)
    dense = [n for n in store.names(pre) if '.mlp.experts.' not in n and '.indexer.' not in n]
    plan = [(('dense', i), dense)]
    if cfg.is_moe(i):
        ex = pre + 'mlp.experts.'
        for e0 in range(0, cfg.E, chunk):
            plan.append((('exp', i, e0), [(ex + s, (e0, min(cfg.E, e0 + chunk))) for s in EXP]))
    return plan
LO_FIRST = True

def dequant4(q, s, z, dtype=torch.float16, lo_first=None):
    lo_first = LO_FIRST if lo_first is None else lo_first
    lo = q & 15
    hi = q >> 4
    c = torch.stack([lo, hi] if lo_first else [hi, lo], -1).reshape(*q.shape[:-1], q.shape[-1] * 2)
    G = c.shape[-1] // s.shape[-1]
    w = (c.reshape(*c.shape[:-1], s.shape[-1], G).to(dtype) - z.to(dtype).unsqueeze(-1)) * s.to(dtype).unsqueeze(-1)
    return w.reshape(c.shape)

def rms(x, w, eps, out=torch.float16):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * w.float()).to(out)

def lin(x, w):
    return x @ w.t()

def silu_mul(g, u, out=torch.float16):
    return (F.silu(g.float()) * u.float()).to(out)

def mlp_tok(x, wg, wu, wd, chunk=8192):
    out = torch.empty(x.shape[0], wd.shape[0], dtype=x.dtype, device=x.device)
    for a in range(0, x.shape[0], chunk):
        xb = x[a:a + chunk]
        out[a:a + chunk] = lin(silu_mul(lin(xb, wg), lin(xb, wu), x.dtype), wd)
    return out

def rope_tables(cfg, pos, device):
    inv = 1.0 / cfg.theta ** (torch.arange(0, cfg.rope, 2, dtype=torch.float32, device=device) / cfg.rope)
    ang = pos.float().unsqueeze(-1) * inv
    return (ang.cos(), ang.sin())

def rope_il(x, cos, sin):
    x1, x2 = (x[..., 0::2].float(), x[..., 1::2].float())
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)

def mla_layer(x, W, cfg, pre, cache=None, pos0=0):
    B, L, _ = x.shape
    nh = cfg.nh
    dq = cfg.nope + cfg.rope
    sa = pre + 'self_attn.'
    qa = rms(lin(x, W[sa + 'q_a_proj.weight']), W[sa + 'q_a_layernorm.weight'], 1e-06, x.dtype)
    q = lin(qa, W[sa + 'q_b_proj.weight']).reshape(B, L, nh, dq)
    ckv = lin(x, W[sa + 'kv_a_proj_with_mqa.weight'])
    kv = lin(rms(ckv[..., :cfg.kvlr], W[sa + 'kv_a_layernorm.weight'], 1e-06, x.dtype), W[sa + 'kv_b_proj.weight']).reshape(B, L, nh, cfg.nope + cfg.vhd)
    pos = torch.arange(pos0, pos0 + L, device=x.device)
    cos, sin = rope_tables(cfg, pos, x.device)
    q_rot = rope_il(q[..., cfg.nope:], cos.unsqueeze(1), sin.unsqueeze(1))
    k_rot = rope_il(ckv[..., cfg.kvlr:], cos, sin)
    q = torch.cat([q[..., :cfg.nope], q_rot], -1)
    k = torch.cat([kv[..., :cfg.nope], k_rot.unsqueeze(2).expand(B, L, nh, cfg.rope)], -1)
    v = kv[..., cfg.nope:]
    newc = {'k': k[0], 'v': v[0]}
    P = 0
    if cache is not None:
        P = cache['k'].shape[0]
        k = torch.cat([cache['k'].unsqueeze(0).expand(B, -1, -1, -1), k], 1)
        v = torch.cat([cache['v'].unsqueeze(0).expand(B, -1, -1, -1), v], 1)
    assert P + L <= cfg.index_topk, 'DSA would drop keys past index_topk'
    qi = torch.arange(L, device=x.device).unsqueeze(1)
    ki = torch.arange(P + L, device=x.device).unsqueeze(0)
    mask = ki <= qi + P
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=dq ** (-0.5))
    o = o.transpose(1, 2).reshape(B, L, nh * cfg.vhd)
    return (lin(o, W[sa + 'o_proj.weight']), newc)

def route(x, W, cfg, pre):
    logits = x.float() @ W[pre + 'mlp.gate.weight'].float().t()
    scores = logits.sigmoid()
    idx = torch.topk(scores + W[pre + 'mlp.gate.e_score_correction_bias'].float().unsqueeze(0), cfg.topk, dim=-1, sorted=False).indices
    wts = scores.gather(1, idx)
    if cfg.renorm:
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
    return (idx, wts * cfg.rsf)

class MoEAcc:

    def __init__(self, x, W, cfg, pre):
        self.cfg = cfg
        self.pre = pre
        self.x = x
        self.idx, self.wts = route(x, W, cfg, pre)
        fe = self.idx.reshape(-1)
        self.order = torch.argsort(fe)
        self.tok = self.order // cfg.topk
        self.w = self.wts.reshape(-1)[self.order].float()
        cnt = torch.bincount(fe, minlength=cfg.E)
        self.start = [0] + torch.cumsum(cnt, 0).tolist()
        self.y = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)

    def used(self):
        u = torch.zeros(self.cfg.E, dtype=torch.bool, device=self.x.device)
        u[self.idx.reshape(-1)] = True
        return u

    def feed(self, e0, Wg, Wu, Wd):
        for j in range(Wg.shape[0]):
            a, b = (self.start[e0 + j], self.start[e0 + j + 1])
            if a == b:
                continue
            rows = self.tok[a:b]
            xb = self.x[rows]
            o = lin(silu_mul(lin(xb, Wg[j]), lin(xb, Wu[j]), xb.dtype), Wd[j])
            self.y.index_add_(0, rows, o.float() * self.w[a:b].unsqueeze(1))

    def finish(self, W):
        sh = self.pre + 'mlp.shared_experts.'
        s = mlp_tok(self.x, W[sh + 'gate_proj.weight'], W[sh + 'up_proj.weight'], W[sh + 'down_proj.weight'])
        y = self.y
        self.y = None
        return y.to(self.x.dtype) + s

def to_dev(d, dev, half=torch.float16):
    out = {}
    for k, v in d.items():
        v = v.to(dev, non_blocking=False)
        out[k] = v.to(half) if v.dtype in (torch.bfloat16, torch.float16) else v
    return out

def expert_mats(d, cfg, i, s0, sub, dv, dtype):
    ex = lp(i) + 'mlp.experts.'
    g = lambda nm: d[ex + nm][s0:s0 + sub].to(dv, non_blocking=False)
    gu = dequant4(g('gate_up_proj::q'), g('gate_up_proj::scale'), g('gate_up_proj::zp'), dtype)
    dn = dequant4(g('down_proj::q'), g('down_proj::scale'), g('down_proj::zp'), dtype)
    return (gu[:, :cfg.mi], gu[:, cfg.mi:], dn)

class Group:

    def __init__(self, seqs, device, bucket_tokens=4096):
        self.seqs = seqs
        self.dev = device
        self.lens = [len(s) for s in seqs]
        self.off = np.concatenate([[0], np.cumsum(self.lens)]).astype(np.int64)
        self.n = int(self.off[-1])
        order = np.argsort(self.lens)[::-1]
        self.buckets = []
        cur = []
        for i in order:
            if cur and (len(cur) + 1) * self.lens[cur[0]] > bucket_tokens:
                self.buckets.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            self.buckets.append(cur)
        self.bidx = []
        for bk in self.buckets:
            Lm = self.lens[bk[0]]
            pos = torch.full((len(bk), Lm), -1, dtype=torch.long)
            for r, i in enumerate(bk):
                pos[r, :self.lens[i]] = torch.arange(self.off[i], self.off[i + 1])
            self.bidx.append(pos.to(device))

    def seq_op(self, x_tok, fn):
        out = None
        for pos in self.bidx:
            ob = fn(x_tok[pos.clamp(min=0)])
            if out is None:
                out = torch.empty(self.n, ob.shape[-1], dtype=ob.dtype, device=x_tok.device)
            m = pos >= 0
            out[pos[m]] = ob[m]
        return out

class GState:

    def __init__(self, cfg, prefix_ids, seqs, dev, dtype, pool_layers, bucket_tokens=4096):
        self.cfg = cfg
        self.dev = torch.device(dev)
        self.dtype = dtype
        self.pool_layers = set(pool_layers)
        self.P = len(prefix_ids)
        self.prefix_ids = prefix_ids
        self.seqs = seqs
        self.grp = Group(seqs, self.dev, bucket_tokens)
        g = self.grp
        t2p = np.zeros(g.n, np.int64)
        first = np.zeros(g.n, bool)
        for j in range(len(seqs)):
            t2p[g.off[j]:g.off[j + 1]] = j
            first[g.off[j]] = True
        self.t2p = torch.as_tensor(t2p, device=self.dev)
        self.pw = torch.as_tensor(~first, dtype=torch.float32, device=self.dev)
        self.pcnt = torch.as_tensor(np.maximum(np.array(g.lens) - 1, 1), dtype=torch.float32, device=self.dev)
        self.pooled = {}
        self.a_max = self.m_max = torch.zeros((), device=self.dev)

    def embed(self, emb):
        allids = torch.tensor([t for s in self.seqs for t in s], dtype=torch.long)
        self.h = emb[allids].to(self.dev).float()
        self.hp = emb[torch.tensor(self.prefix_ids, dtype=torch.long)].to(self.dev).float() if self.P else None

    def norm(self, w, pool_key=None, chunk=8192):
        n = self.h.shape[0]
        out = torch.empty(n, self.cfg.H, dtype=self.dtype, device=self.dev)
        wf = w.float()
        ps = torch.zeros(len(self.seqs), self.cfg.H, dtype=torch.float32, device=self.dev) if pool_key is not None else None
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            x = self.h[a:b]
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps) * wf
            if ps is not None:
                ps.index_add_(0, self.t2p[a:b], y * self.pw[a:b].unsqueeze(1))
            out[a:b] = y.to(self.dtype)
        if ps is not None:
            self.pooled[pool_key] = (ps / self.pcnt.unsqueeze(1)).cpu()
        return out

    def attn(self, i, W):
        pre = lp(i)
        w_in = W[pre + 'input_layernorm.weight']
        xn = self.norm(w_in, i if i in self.pool_layers else None)
        cache = None
        if self.P:
            xpn = rms(self.hp, w_in, self.cfg.eps, self.dtype)
            ap, cache = mla_layer(xpn.unsqueeze(0), W, self.cfg, pre, None, 0)
            self.hp = self.hp + ap[0].float()
        a = self.grp.seq_op(xn, lambda xb: mla_layer(xb, W, self.cfg, pre, cache, self.P)[0])
        del xn
        self.h.add_(a)
        self.a_max = a.abs().max()

    def mlp_begin(self, i, W):
        pre = lp(i)
        w = W[pre + 'post_attention_layernorm.weight']
        self.x2 = self.norm(w)
        self.x2p = rms(self.hp, w, self.cfg.eps, self.dtype) if self.P else None
        if not self.cfg.is_moe(i):
            return None
        self.accs = [MoEAcc(self.x2, W, self.cfg, pre)] + ([MoEAcc(self.x2p, W, self.cfg, pre)] if self.P else [])
        u = self.accs[0].used()
        for acc in self.accs[1:]:
            u |= acc.used()
        return u.cpu().numpy()

    def feed(self, e0, Wg, Wu, Wd):
        for acc in self.accs:
            acc.feed(e0, Wg, Wu, Wd)

    def mlp_end(self, i, W):
        pre = lp(i)
        if self.cfg.is_moe(i):
            m = self.accs[0].finish(W)
            mp = self.accs[1].finish(W) if self.P else None
            self.accs = None
        else:
            dm = pre + 'mlp.'
            m = mlp_tok(self.x2, W[dm + 'gate_proj.weight'], W[dm + 'up_proj.weight'], W[dm + 'down_proj.weight'])
            mp = mlp_tok(self.x2p, W[dm + 'gate_proj.weight'], W[dm + 'up_proj.weight'], W[dm + 'down_proj.weight']) if self.P else None
        self.h.add_(m)
        if self.P:
            self.hp = self.hp + mp.float()
        self.m_max = m.abs().max()
        self.x2 = self.x2p = None

    def final(self, Wf):
        g = self.grp
        hn = self.norm(Wf[PFX + 'norm.weight'], 'final')
        self.h = None
        lm = Wf['lm_head.weight']
        tgt = torch.full((g.n,), -1, dtype=torch.long)
        for j, s in enumerate(self.seqs):
            tgt[g.off[j]:g.off[j + 1] - 1] = torch.tensor(s[1:], dtype=torch.long)
        tgt = tgt.to(self.dev)
        out = {k: torch.empty(g.n, dtype=torch.float32, device=self.dev) for k in ('logp', 'ent', 'm2', 'top1')}
        for a in range(0, g.n, 1024):
            b = min(g.n, a + 1024)
            lg = (hn[a:b] @ lm.t()).float()
            lpr = lg.log_softmax(-1)
            del lg
            p = lpr.exp()
            t = tgt[a:b].clamp(min=0)
            out['logp'][a:b] = lpr.gather(1, t.unsqueeze(1)).squeeze(1)
            pl = p * lpr
            out['ent'][a:b] = -pl.sum(-1)
            out['m2'][a:b] = (pl * lpr).sum(-1)
            del pl, p
            out['top1'][a:b] = (lpr.argmax(-1) == t).float()
            del lpr
        out = {k: v.cpu() for k, v in out.items()}
        res = {k: [v[g.off[j]:g.off[j + 1] - 1].numpy() for j in range(len(self.seqs))] for k, v in out.items()}
        res['pooled'] = {k: list(v) for k, v in self.pooled.items()}
        return res

def run_groups(store, cfg, prefix_ids, groups, layers=None, chunk=16, sub=4, log=print, pool_layers=(), stats_every=8, dtype=torch.float16, bucket_tokens=4096, final=True):
    L = cfg.L if layers is None else layers
    plan = [(('emb',), [PFX + 'embed_tokens.weight'])]
    for i in range(L):
        plan += layer_plan(store, cfg, i, chunk)
    if final:
        plan.append((('final',), [PFX + 'norm.weight', 'lm_head.weight']))
    missing = [it if isinstance(it, str) else it[0] for _, items in plan for it in items if (it if isinstance(it, str) else it[0]) not in store.loc]
    assert not missing, ('missing tensors', missing[:8])
    pf = Prefetch(store, plan)
    sts = [GState(cfg, prefix_ids, seqs, dev, dtype, pool_layers, bucket_tokens) for dev, seqs in groups]
    devs = []
    for st in sts:
        if st.dev not in devs:
            devs.append(st.dev)
    emb = pf.get(('emb',))[PFX + 'embed_tokens.weight']
    for st in sts:
        st.embed(emb)
    del emb
    t_start = time.time()
    T = {'deq': 0.0, 'skip': 0}
    for i in range(L):
        t0 = time.time()
        Wh = pf.get(('dense', i))
        Wd = {d: to_dev(Wh, d, dtype) for d in devs}
        del Wh
        for st in sts:
            st.attn(i, Wd[st.dev])
        useds = [st.mlp_begin(i, Wd[st.dev]) for st in sts]
        if cfg.is_moe(i):
            used = np.any(np.stack(useds), 0)
            T['skip'] += int((~used).sum())
            for e0 in range(0, cfg.E, chunk):
                ne = min(cfg.E, e0 + chunk) - e0
                d = pf.get(('exp', i, e0))
                for s0 in range(0, ne, sub):
                    lo, hi = (e0 + s0, min(e0 + ne, e0 + s0 + sub))
                    need = [dv for dv in devs if any((st.dev == dv and u[lo:hi].any() for st, u in zip(sts, useds)))]
                    if not need:
                        continue
                    td = time.time()
                    Wx = {dv: expert_mats(d, cfg, i, s0, sub, dv, dtype) for dv in need}
                    T['deq'] += time.time() - td
                    for st, u in zip(sts, useds):
                        if u[lo:hi].any():
                            st.feed(lo, *Wx[st.dev])
                    del Wx
                del d
        for st in sts:
            st.mlp_end(i, Wd[st.dev])
        del Wd
        if stats_every and i % stats_every == 0:
            hm = max((st.h.abs().max().item() for st in sts))
            am = max((st.a_max.item() for st in sts))
            mm = max((st.m_max.item() for st in sts))
            log('layer %2d %s  %.1fs  |h| max %.3g |a| max %.3g |m| max %.3g  wait %.0fs deq %.0fs read %.2f GB/s  t %.0fs' % (i, 'moe' if cfg.is_moe(i) else 'dense', time.time() - t0, hm, am, mm, pf.wait, T['deq'], store.bytes / max(store.secs, 1e-09) / 1000000000.0, time.time() - t_start))
    times = dict(T, total=time.time() - t_start, wait=pf.wait, read_gb=store.bytes / 1000000000.0)
    if not final:
        return [{'pooled': {k: list(v) for k, v in st.pooled.items()}, 'times': times} for st in sts]
    Wfh = pf.get(('final',))
    out = []
    for st in sts:
        Wf = to_dev(Wfh, st.dev, dtype)
        out.append(st.final(Wf))
        del Wf
    for r in out:
        r['times'] = times
    return out
