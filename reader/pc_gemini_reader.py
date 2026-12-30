"""Gemini-only reader ("Gemini 専用の読み手"), trained on one small GPU (4-bit backbone + LoRA, the plan-B recipe).

It learns only to tell the four Gemini models apart (gemini-3.1-pro-preview / 3.6-flash / 3.7-flash / 3.8-flash), from
the Open Pool subset in gemini_set/gemini_pool.parquet. The competition's train.csv is NOT used for training, so its
predictions on all train.csv rows are an honest check for the blend (cv/exp31_gemini_specialist.py).

    python pc_gemini_reader.py --pool gemini_pool.parquet --train_csv train.csv --out out_gem
Options: --model Qwen/Qwen3-1.7B-Base (default) or Qwen/Qwen3-8B-Base, --epochs 1, --limit 400 (quick code check),
         --cpu (code check on the CPU with a small model)
Run the same command again after a stop: finished steps are kept (weights after training, then the predictions).
"""
import argparse, gc, json, math, os, random, time
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from transformers import AutoConfig, AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
ap.add_argument("--pool", required=True)
ap.add_argument("--train_csv", required=True)
ap.add_argument("--out", default="out_gem")
ap.add_argument("--keep", type=int, default=36)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--suffix", default="\nQuestion: Which AI language model wrote this passage?\nAnswer:")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="code check: use only this many pool rows")
ap.add_argument("--labels", default="gemini-3.1-pro-preview,gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash",
                help="comma list of the classes to tell apart, e.g. gemini-3.7-flash,gemini-3.8-flash for a pair reader")
a = ap.parse_args()

T0 = time.time()
cuda = torch.cuda.is_available() and not a.cpu
DEV = torch.device("cuda:0" if cuda else "cpu")
DT = torch.float16 if cuda else torch.float32


def log(*x):
    msg = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(v) for v in x)
    print(msg, flush=True)
    with open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


os.makedirs(a.out, exist_ok=True)
for f in (a.pool, a.train_csv):  # check the files before the slow model load
    if not os.path.isfile(f):
        raise SystemExit(f"file not found: {os.path.abspath(f)}  (put it in this folder, or give its full path)")
if not cuda and not a.cpu:
    raise SystemExit("No CUDA GPU visible to PyTorch (see the guide), or pass --cpu for a code check.")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

# ---------------- data ----------------
LABELS = a.labels.split(",")
L2I = {l: i for i, l in enumerate(LABELS)}
pool = pd.read_parquet(a.pool)
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
if a.limit:
    pool = pool.groupby(["model", "hold"]).head(max(4, a.limit // 8)).reset_index(drop=True)
train = pd.read_csv(a.train_csv)
n_pool = len(pool)
texts = list(pool.text) + list(train.text)   # rows 0..n_pool-1: pool; after that: train.csv (prediction only)
y = np.full(len(texts), -1)
y[:n_pool] = pool.model.map(L2I).to_numpy()
TR = np.where(~pool.hold.to_numpy())[0]
HO = np.where(pool.hold.to_numpy())[0]
TE = np.arange(n_pool, len(texts))
log(f"pool rows: train {len(TR)}, held-out check {len(HO)}; train.csv rows to predict {len(TE)}; device {DEV}")

tok = AutoTokenizer.from_pretrained(a.model)
SUF = tok(a.suffix, add_special_tokens=False)["input_ids"] if a.suffix else []
ids_all = [ids[: a.max_len] + SUF for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def batches(idx, bs, shuffle, seed):
    """length-bucketed batches over the row numbers in idx"""
    order = np.random.default_rng(seed).permutation(idx) if shuffle else np.asarray(idx)
    out = []
    for c in range(0, len(order), bs * 64):
        chunk = sorted(order[c: c + bs * 64], key=lambda i: len(ids_all[i]))
        out += [chunk[i: i + bs] for i in range(0, len(chunk), bs)]
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def collate(idx):
    m = max(len(ids_all[i]) for i in idx)
    x = torch.full((len(idx), m), tok.pad_token_id or 0, dtype=torch.long)
    att = torch.zeros((len(idx), m), dtype=torch.long)
    pm = torch.zeros((len(idx), m), dtype=torch.long)
    for r, i in enumerate(idx):
        n = len(ids_all[i])
        x[r, :n] = torch.tensor(ids_all[i]); att[r, :n] = 1
        pm[r, 1: n - len(SUF)] = 1
    return x.to(DEV), att.to(DEV), pm.to(DEV)


# ---------------- model (same as train_reader.py, backbone in 4-bit) ----------------
class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32, drop=0.05):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=DEV))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=DEV))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale, self.drop = alpha / r, nn.Dropout(drop)

    def forward(self, x):
        return self.base(x) + (self.drop(x).to(self.A.dtype) @ self.A.t() @ self.B.t()).to(x.dtype) * self.scale


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = AutoConfig.from_pretrained(a.model)
        cfg.num_hidden_layers = min(a.keep, cfg.num_hidden_layers)
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[: cfg.num_hidden_layers]
        kw = dict(config=cfg, torch_dtype=DT, low_cpu_mem_usage=True)
        if cuda:
            from transformers import BitsAndBytesConfig
            kw["device_map"] = {"": 0}
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)
        try:  # newer transformers may swap in hub kernels that need triton (missing on Windows)
            bb = AutoModel.from_pretrained(a.model, use_kernels=False, **kw)
        except TypeError:
            bb = AutoModel.from_pretrained(a.model, **kw)
        for p in bb.parameters():
            p.requires_grad_(False)
        for layer in bb.layers:
            for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for n in names:
                    setattr(parent, n, LoRA(getattr(parent, n)))
        bb.config.use_cache = False
        bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        bb.enable_input_require_grads()
        self.bb = bb
        H, K = bb.config.hidden_size, cfg.num_hidden_layers
        self.pick = sorted({max(1, round(f * K)) for f in (0.25, 0.40, 0.55, 0.70, 0.85)} | {K})
        self.norms = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
        self.mix = nn.Parameter(torch.zeros(len(self.pick)))
        self.drop = nn.Dropout(0.1)
        self.norms_last = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
        self.mix_last = nn.Parameter(torch.zeros(len(self.pick)))
        self.head = nn.Linear(H * 2, len(LABELS))

    def forward(self, x, att, pm):
        hs = self.bb(input_ids=x, attention_mask=att, output_hidden_states=True).hidden_states
        m = pm.unsqueeze(-1).float()
        pooled = [(hs[k].float() * m).sum(1) / m.sum(1).clamp(min=1) for k in self.pick]
        z = sum(w * ln(p) for w, ln, p in zip(torch.softmax(self.mix, 0), self.norms, pooled))
        last = att.sum(1) - 1
        rows = torch.arange(x.shape[0], device=x.device)
        zl = sum(w * ln(hs[k][rows, last].float()) for w, ln, k in zip(torch.softmax(self.mix_last, 0), self.norms_last, self.pick))
        return self.head(self.drop(torch.cat([z, zl], -1)))


log(f"loading {a.model} (first {a.keep} layers, {'4-bit' if cuda else 'fp32 on CPU'})")
model = Reader()
for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.norms.to(DEV); model.norms_last.to(DEV); model.head.to(DEV)
model.mix.data = model.mix.data.to(DEV); model.mix_last.data = model.mix_last.data.to(DEV)
trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
gc.collect()
log(f"loaded; trainable {sum(p.numel() for p in trainable.values()) / 1e6:.1f} M; pooled layers {model.pick}")


def predict(idx):
    model.eval()
    out = np.zeros((len(idx), len(LABELS)), dtype=np.float32)
    pos = {r: k for k, r in enumerate(idx)}
    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=cuda):
        for b in batches(idx, 8, False, 0):
            out[[pos[r] for r in b]] = torch.log_softmax(model(*collate(b)).float(), -1).cpu().numpy()
    return out


def ba(yt, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(yt, pred))


# ---------------- 1. train on the pool ----------------
wpath = os.path.join(a.out, "gemini_reader.safetensors")
from safetensors.torch import load_file, save_file
if os.path.exists(wpath):
    W = load_file(wpath)
    assert set(W) == set(trainable), "saved weights do not match this model (different --model or --keep?)"
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(W[n].to(p.device, torch.float32))
    log("training already done: loaded", wpath)
else:
    head_names = ("norms", "mix", "head", "norms_last", "mix_last")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in trainable.items() if not n.startswith(head_names)], "lr": a.lr},
        {"params": [p for n, p in trainable.items() if n.startswith(head_names)], "lr": a.lr * 10},
    ], weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    all_b = sum((batches(TR, a.bs, True, a.seed * 100 + e) for e in range(math.ceil(a.epochs))), [])
    all_b = all_b[: int(len(batches(TR, a.bs, False, 0)) * a.epochs)]
    total = max(1, len(all_b) // a.accum)
    warm = max(1, int(0.03 * total))
    model.train()
    t, losses, it = time.time(), [], iter(all_b)
    for step in range(total):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g, b0 in zip(opt.param_groups, base_lrs):
            g["lr"] = b0 * f
        for _ in range(a.accum):
            b = next(it)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=cuda):
                loss = Fn.cross_entropy(model(*collate(b)).float(), torch.tensor(y[b], device=DEV), label_smoothing=0.05) / a.accum
            scaler.scale(loss).backward()
            losses.append(loss.item() * a.accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 20 == 0 or step + 1 == total:
            el = time.time() - t
            log(f"step {step + 1}/{total} loss {np.mean(losses[-80:]):.4f} eta {el / (step + 1) * (total - step - 1) / 60:.0f} min")
    save_file({n: p.detach().cpu().contiguous() for n, p in trainable.items()}, wpath)
    log(f"training finished in {(time.time() - t) / 60:.1f} min; saved {wpath}")
    del opt; gc.collect()
    if cuda:
        torch.cuda.empty_cache()

# ---------------- 2. check on held-out pool prompts, then predict every train.csv row ----------------
lp_ho = predict(HO)
ba_ho = ba(y[HO], lp_ho.argmax(1))
log(f"held-out pool check ({len(LABELS)} classes, chance {1 / len(LABELS):.2f}): BA {ba_ho:.4f} on {len(HO)} rows")
t = time.time()
lp_te = predict(TE)
np.savez(os.path.join(a.out, "gemini_train_lp.npz"), ids=train.id.to_numpy().astype(str), lp=lp_te, labels=np.array(LABELS))
gm = train.model.isin(LABELS).to_numpy()
ba_tr = ba(train.model[gm].map(L2I).to_numpy(), lp_te[gm].argmax(1))
log(f"train.csv Gemini rows (never trained on): BA {ba_tr:.4f} on {gm.sum()} rows ({(time.time() - t) / 60:.1f} min for all {len(TE)} rows)")
pair = {}
if len(LABELS) == 2:  # pair reader: AUC of "first label" on held-out pool rows and on the host's train rows
    from sklearn.metrics import roc_auc_score
    pair["auc_pool_heldout"] = round(float(roc_auc_score(y[HO] == 0, lp_ho[:, 0] - lp_ho[:, 1])), 4)
    pair["auc_train_host"] = round(float(roc_auc_score(train.model[gm].to_numpy() == LABELS[0], lp_te[gm, 0] - lp_te[gm, 1])), 4)
    log("pair AUC:", pair, "(the 0.780-line stack has 0.713 on the host's 3.7 vs 3.8 rows; beat it to continue)")
rep = dict(ba_pool_heldout=round(ba_ho, 4), ba_train_gemini=round(ba_tr, 4), **pair, args=vars(a), minutes_this_run=round((time.time() - T0) / 60, 1))
json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
log("ALL DONE:", json.dumps({k: v for k, v in rep.items() if k != "args"}))
log(f"send these files: {a.out}/gemini_train_lp.npz, {a.out}/report.json, {a.out}/log.txt")
