"""Stage 0 of our own reader: reproduce the public reader recipe (siddhantrajhans, discussion 767293) on 2xT4.

Recipe: decoder backbone cut to its first K layers; six layers (25, 40, 55, 70, 85 % of depth and the last) mean-pooled with
the first token masked, LayerNorm-ed, mixed by softmax weights, dropout 0.1, linear head over 18 labels. LoRA r 16, alpha 32,
dropout 0.05 on q/k/v/o/gate/up/down. AdamW (weight decay 0.01, head lr x10), cosine with 3 % warmup, label smoothing 0.05,
lr 1e-4, 384 tokens. Stage 1 only: trained on Open Pool rows, never on train.csv, so its predictions on all 2,699 train rows
are out of sample (the published "alone on train" numbers are measured the same way).

Clean evaluation: pool rows near a train prompt (flags / similarity >= 0.20 / near-duplicate) are dropped.
The run stops by a time budget: after 20 steps it measures the speed and sizes the schedule to fit.

    torchrun --nproc_per_node 2 train_reader.py --model_dir DIR --pool PARQUET --train_csv CSV --out DIR
    python train_reader.py ... --cpu_test        (tiny local check)
"""
import argparse, gc, json, math, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import torch.distributed as dist
from transformers import AutoConfig, AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--train_csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--keep", type=int, default=24)
ap.add_argument("--per_class", type=int, default=3500)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--budget_h", type=float, default=8.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exclude", default="", help="extra pool filter, a pandas query string evaluated on the pool (rows matching are dropped)")
ap.add_argument("--prefix", default="", help="plan A: instruction put before every passage (left out of the pooled mean)")
ap.add_argument("--suffix", default="", help="plan B: question put after every passage; adds the last token's state to the head")
ap.add_argument("--cpu_test", action="store_true")
a = ap.parse_args()

T0 = time.time()
DDP = int(os.environ.get("WORLD_SIZE", "1")) > 1
if DDP:
    dist.init_process_group("nccl")
RANK = dist.get_rank() if DDP else 0
WORLD = dist.get_world_size() if DDP else 1
DEV = torch.device("cpu") if a.cpu_test else torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
if DEV.type == "cuda":
    torch.cuda.set_device(DEV)
DT = torch.float32 if a.cpu_test else torch.float16


def log(*x):
    if RANK == 0:
        print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)


random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

# ---------------- data ----------------
train = pd.read_csv(a.train_csv)
LABELS = sorted(train.model.unique())
assert len(LABELS) == 18
L2I = {l: i for i, l in enumerate(LABELS)}
pool = pd.read_parquet(a.pool)
n0 = len(pool)
keep = pool.model.isin(LABELS) & pool.text.notna()
for flag in ("flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"):
    if flag in pool:
        keep &= ~pool[flag].fillna(False).astype(bool)
if "max_sim_train_prompt" in pool:
    keep &= pool.max_sim_train_prompt.fillna(0) < 0.20
if "max_cos_train" in pool:
    keep &= pool.max_cos_train.fillna(0) < 0.90
keep &= ~pool.text.isin(set(train.text))
pool = pool[keep]
if a.exclude:
    pool = pool[~pool.eval(a.exclude, engine="python")]
rng = np.random.default_rng(a.seed)
parts = []
for l in LABELS:
    d = pool[pool.model == l]
    parts.append(d.iloc[rng.permutation(len(d))[: a.per_class]])
data = pd.concat(parts).reset_index(drop=True)
n_kept = len(pool)
log(f"pool {n0} rows -> {n_kept} after filters -> {len(data)} sampled; per class min {data.model.value_counts().min()} max {data.model.value_counts().max()}")

del pool, parts; gc.collect()
tok = AutoTokenizer.from_pretrained(a.model_dir)


PRE = tok(a.prefix, add_special_tokens=False)["input_ids"] if a.prefix else []
SUF = tok(a.suffix, add_special_tokens=False)["input_ids"] if a.suffix else []


def encode(texts):
    """[prefix] + passage (cut to max_len) + [suffix]; the pooled mean only covers the passage."""
    return [PRE + ids[: a.max_len] + SUF for ids in tok(list(texts), add_special_tokens=False)["input_ids"]]


ids_all = encode(data.text)
y_all = data.model.map(L2I).to_numpy()


def batches(ids, bs, shuffle, seed):
    """length-bucketed batches: sort inside chunks of 64 batches, then shuffle the batches"""
    order = np.random.default_rng(seed).permutation(len(ids)) if shuffle else np.arange(len(ids))
    out = []
    for c in range(0, len(order), bs * 64):
        chunk = sorted(order[c: c + bs * 64], key=lambda i: len(ids[i]))
        out += [chunk[i: i + bs] for i in range(0, len(chunk), bs)]
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def collate(ids, idx):
    m = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), m), tok.pad_token_id or 0, dtype=torch.long)
    att = torch.zeros((len(idx), m), dtype=torch.long)
    pm = torch.zeros((len(idx), m), dtype=torch.long)  # passage tokens only
    for r, i in enumerate(idx):
        n = len(ids[i])
        x[r, :n] = torch.tensor(ids[i]); att[r, :n] = 1
        pm[r, max(len(PRE), 1): n - len(SUF)] = 1  # without a prefix, the first token is left out as before
    return x, att, pm


# ---------------- model ----------------
class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32, drop=0.05):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale, self.drop = alpha / r, nn.Dropout(drop)

    def forward(self, x):
        return self.base(x) + (self.drop(x).to(self.A.dtype) @ self.A.t() @ self.B.t()).to(x.dtype) * self.scale


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        # Build only the first `keep` layers and put the weights straight on this GPU:
        # loading the full 8B model in host RAM twice (one copy per DDP rank) got the run killed.
        cfg = AutoConfig.from_pretrained(a.model_dir)
        cfg.num_hidden_layers = a.keep
        if hasattr(cfg, "layer_types") and cfg.layer_types:
            cfg.layer_types = cfg.layer_types[: a.keep]
        kw = dict(config=cfg, torch_dtype=DT, low_cpu_mem_usage=True)
        if DEV.type == "cuda":
            kw["device_map"] = {"": DEV.index}
        bb = AutoModel.from_pretrained(a.model_dir, **kw)
        for p in bb.parameters():
            p.requires_grad_(False)
        for layer in bb.layers:
            for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for n in names:
                    setattr(parent, n, LoRA(getattr(parent, n)))
        bb.config.use_cache = False
        if not a.cpu_test:
            bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.bb = bb
        H = bb.config.hidden_size
        self.pick = sorted({max(1, round(f * a.keep)) for f in (0.25, 0.40, 0.55, 0.70, 0.85)} | {a.keep})
        self.norms = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
        self.mix = nn.Parameter(torch.zeros(len(self.pick)))
        self.drop = nn.Dropout(0.1)
        if SUF:  # plan B: the state at the answer position, from the same layers
            self.norms_last = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
            self.mix_last = nn.Parameter(torch.zeros(len(self.pick)))
        self.head = nn.Linear(H * (2 if SUF else 1), len(LABELS))

    def forward(self, x, att, pm):
        hs = self.bb(input_ids=x, attention_mask=att, output_hidden_states=True).hidden_states
        m = pm.unsqueeze(-1).float()
        pooled = [(hs[k].float() * m).sum(1) / m.sum(1).clamp(min=1) for k in self.pick]
        z = sum(w * ln(p) for w, ln, p in zip(torch.softmax(self.mix, 0), self.norms, pooled))
        if SUF:
            last = att.sum(1) - 1  # right padding: last real token = end of the question
            rows = torch.arange(x.shape[0], device=x.device)
            zl = sum(w * ln(hs[k][rows, last].float()) for w, ln, k in zip(torch.softmax(self.mix_last, 0), self.norms_last, self.pick))
            z = torch.cat([z, zl], -1)
        return self.head(self.drop(z))


for r in range(WORLD):  # ranks load one after the other to keep host RAM low
    if r == RANK:
        model = Reader()
        gc.collect()
    if DDP:
        dist.barrier()
for n, p in model.named_parameters():  # trainable parts stay fp32
    if p.requires_grad:
        p.data = p.data.float()
model.to(DEV)
trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
log(f"backbone cut to {a.keep} layers, pooled layers {model.pick}, trainable {sum(p.numel() for _, p in trainable) / 1e6:.1f} M")
net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[DEV.index]) if DDP else model
head_names = ("norms", "mix", "head", "norms_last", "mix_last")
opt = torch.optim.AdamW([
    {"params": [p for n, p in trainable if not n.startswith(head_names)], "lr": a.lr},
    {"params": [p for n, p in trainable if n.startswith(head_names)], "lr": a.lr * 10},
], weight_decay=0.01)
base_lrs = [g["lr"] for g in opt.param_groups]
scaler = torch.amp.GradScaler("cuda", enabled=not a.cpu_test)

# ---------------- training ----------------
all_b = batches(ids_all, a.bs, True, a.seed)
if a.epochs > 1:  # each extra pass reshuffles the batches; a fractional last pass is cut
    all_b = sum((batches(ids_all, a.bs, True, a.seed + e) for e in range(math.ceil(a.epochs))), [])
all_b = all_b[: int(len(batches(ids_all, a.bs, False, 0)) * a.epochs)]
my_b = all_b[RANK::WORLD]
planned = len(my_b) // a.accum
TOTAL = planned
budget_s = a.budget_h * 3600


def lr_at(step):
    w = max(1, int(0.03 * TOTAL))
    return step / w if step < w else 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(1, TOTAL - w))))


net.train()
step, t_start, losses = 0, time.time(), []
it = iter(my_b)
while step < TOTAL:
    for g, b0 in zip(opt.param_groups, base_lrs):
        g["lr"] = b0 * lr_at(step)
    for k in range(a.accum):
        idx = next(it)
        x, att, pm = collate(ids_all, idx)
        yy = torch.tensor(y_all[idx], device=DEV)
        sync = (k == a.accum - 1) or not DDP
        ctx = net.no_sync() if (DDP and not sync) else torch.enable_grad()
        with ctx, torch.autocast(DEV.type, dtype=torch.float16, enabled=not a.cpu_test):
            loss = Fn.cross_entropy(net(x.to(DEV), att.to(DEV), pm.to(DEV)).float(), yy, label_smoothing=0.05) / a.accum
            scaler.scale(loss).backward()
        losses.append(loss.item() * a.accum)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1
    if step == 20 and not a.cpu_test:  # size the schedule to the time budget
        sps = (time.time() - t_start) / 20
        fit = int((budget_s - (time.time() - T0)) / sps * 0.95)
        t = torch.tensor([min(planned, fit)], device=DEV)
        if DDP:
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
        TOTAL = int(t.item())
        log(f"{sps:.2f} s/step -> {TOTAL} of {planned} planned steps ({TOTAL * a.accum * a.bs * WORLD} passages)")
    if step % 50 == 0 or step == TOTAL or a.cpu_test:
        el = time.time() - t_start
        log(f"step {step}/{TOTAL} loss {np.mean(losses[-50 * a.accum:]):.4f} lr {opt.param_groups[0]['lr']:.2e} eta {el / step * (TOTAL - step) / 60:.0f} min")

# ---------------- save + evaluate on the official train rows (never seen) ----------------
if RANK == 0:
    os.makedirs(a.out, exist_ok=True)
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    from safetensors.torch import save_file
    save_file(sd, os.path.join(a.out, "reader_trainable.safetensors"))
    model.eval()
    ids_tr = encode(train.text)
    lp = np.zeros((len(train), len(LABELS)), dtype=np.float32)
    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=not a.cpu_test):
        for idx in batches(ids_tr, 16, False, 0):
            x, att, pm = collate(ids_tr, idx)
            lp[idx] = torch.log_softmax(model(x.to(DEV), att.to(DEV), pm.to(DEV)).float(), -1).cpu().numpy()
    from sklearn.metrics import balanced_accuracy_score
    yt = train.model.map(L2I).to_numpy()
    ba = balanced_accuracy_score(yt, lp.argmax(1))
    rec = {l: float((lp.argmax(1)[yt == i] == i).mean()) for i, l in enumerate(LABELS)}
    np.savez(os.path.join(a.out, "train_lp.npz"), ids=train.id.to_numpy().astype(str), lp=lp, labels=np.array(LABELS))
    rep = dict(ba_on_train=round(float(ba), 4), recall=rec, steps=step, passages=step * a.accum * a.bs * WORLD,
               sampled=len(data), args=vars(a), minutes=round((time.time() - T0) / 60, 1))
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    log("BA on the 2,699 official train rows:", round(float(ba), 4))
    log("recall:", json.dumps({k: round(v, 3) for k, v in rec.items()}))
if DDP:
    dist.barrier(); dist.destroy_process_group()
