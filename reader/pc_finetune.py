"""Finish ("仕上げ") our plan-B reader on the host's own train rows, on one small GPU (4-bit backbone).

Starting point: the plan-B reader trained on the Open Pool on Kaggle (reader_trainable.safetensors: LoRA + pooling head).
Cross-fitted on 5 prompt-grouped folds (reader/folds_prompt5.csv, the folds our blend checks use): for each fold the
reader is reset to the starting point, finished on the other 4 folds, and predicts the held-out fold. So every train
row gets an out-of-fold prediction, in the same format as train_reader.py's train_lp.npz.

Before the folds it also scores all train rows with the unfinished starting point on the 4-bit backbone
(base_train_lp.npz): this shows how much the 4-bit backbone alone moves the reader versus Kaggle's fp16 run.

Each finished piece is saved at once; run the same command again after a stop and it carries on where it left off.

    python pc_finetune.py --init reader_trainable.safetensors --train_csv train.csv --folds folds_prompt5.csv --out out_ft
Options: --epochs 1 --lr 5e-5 --model Qwen/Qwen3-8B-Base --only_folds 0,1 --cpu (code check with a small model, no --init)
"""
import argparse, gc, json, math, os, random, time
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from transformers import AutoConfig, AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B-Base")
ap.add_argument("--init", default="", help="reader_trainable.safetensors from the Kaggle plan-B run")
ap.add_argument("--train_csv", required=True)
ap.add_argument("--folds", required=True)
ap.add_argument("--out", default="out_ft")
ap.add_argument("--keep", type=int, default=24)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--suffix", default="\nQuestion: Which AI language model wrote this passage?\nAnswer:")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only_folds", default="", help="e.g. 0,1 (default: all five)")
ap.add_argument("--skip_base", action="store_true", help="do not score the unfinished starting point")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="code check: use only this many train rows")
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
for f in [a.train_csv, a.folds] + ([a.init] if a.init else []):  # check the files before the slow model load
    if not os.path.isfile(f):
        raise SystemExit(f"file not found: {os.path.abspath(f)}  (put it in this folder, or give its full path)")
if not cuda and not a.cpu:
    raise SystemExit("No CUDA GPU visible to PyTorch (see the guide), or pass --cpu for a code check.")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

# ---------------- data ----------------
train = pd.read_csv(a.train_csv)
LABELS = sorted(train.model.unique())
assert len(LABELS) == 18
L2I = {l: i for i, l in enumerate(LABELS)}
fo = pd.read_csv(a.folds, dtype={"id": str}).set_index("id").fold
train["fold"] = train.id.astype(str).map(fo)
assert train.fold.notna().all(), "fold file does not cover train.csv"
if a.limit:
    train = train.groupby("fold").head(a.limit // 5).reset_index(drop=True)
y = train.model.map(L2I).to_numpy()
fold = train.fold.to_numpy().astype(int)
log(f"train rows {len(train)}, folds {np.bincount(fold).tolist()}, device {DEV}")

tok = AutoTokenizer.from_pretrained(a.model)
SUF = tok(a.suffix, add_special_tokens=False)["input_ids"] if a.suffix else []
ids_all = [ids[: a.max_len] + SUF for ids in tok(list(train.text), add_special_tokens=False)["input_ids"]]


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
        pm[r, 1: n - len(SUF)] = 1  # passage only, first token left out (same as train_reader.py)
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
if a.init:
    from safetensors.torch import load_file
    START = load_file(a.init)
    miss = set(trainable) ^ set(START)
    assert not miss, f"starting point does not match the model: {sorted(miss)[:5]}"
else:
    START = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    log("no --init: starting from a fresh LoRA (code check only)")


def reset():
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(START[n].to(p.device, torch.float32))


gc.collect()
log(f"loaded; trainable {sum(p.numel() for p in trainable.values()) / 1e6:.1f} M; pooled layers {model.pick}")


def predict(idx):
    model.eval()
    out = np.zeros((len(idx), len(LABELS)), dtype=np.float32)
    pos = {r: k for k, r in enumerate(idx)}
    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=cuda):
        for b in batches(idx, 8, False, 0):
            lp = torch.log_softmax(model(*collate(b)).float(), -1).cpu().numpy()
            out[[pos[r] for r in b]] = lp
    return out


def ba(yt, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(yt, pred))


def save_lp(path, lp):
    np.savez(path, ids=train.id.to_numpy().astype(str), lp=lp, labels=np.array(LABELS))


# ---------------- 0. the starting point on the 4-bit backbone ----------------
base_path = os.path.join(a.out, "base_train_lp.npz")
if not a.skip_base and not os.path.exists(base_path):
    reset()
    t = time.time()
    lp0 = predict(np.arange(len(train)))
    save_lp(base_path, lp0)
    log(f"starting point, 4-bit backbone: BA {ba(y, lp0.argmax(1)):.4f} on {len(train)} rows ({(time.time() - t) / 60:.1f} min)")

# ---------------- 1. finish on 4 folds, predict the 5th ----------------
folds = [int(f) for f in a.only_folds.split(",")] if a.only_folds else sorted(int(f) for f in set(fold))
for k in folds:
    fpath = os.path.join(a.out, f"fold{k}.npz")
    if os.path.exists(fpath):
        log(f"fold {k}: already done, skipped")
        continue
    reset()
    tr_idx, va_idx = np.where(fold != k)[0], np.where(fold == k)[0]
    head_names = ("norms", "mix", "head", "norms_last", "mix_last")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in trainable.items() if not n.startswith(head_names)], "lr": a.lr},
        {"params": [p for n, p in trainable.items() if n.startswith(head_names)], "lr": a.lr * 10},
    ], weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    all_b = sum((batches(tr_idx, a.bs, True, a.seed * 100 + k * 10 + e) for e in range(math.ceil(a.epochs))), [])
    all_b = all_b[: int(len(batches(tr_idx, a.bs, False, 0)) * a.epochs)]
    total = max(1, len(all_b) // a.accum)
    warm = max(1, int(0.05 * total))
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
        if (step + 1) % 10 == 0 or step + 1 == total:
            el = time.time() - t
            log(f"fold {k}: step {step + 1}/{total} loss {np.mean(losses[-40:]):.4f} eta {el / (step + 1) * (total - step - 1) / 60:.0f} min")
    lpk = predict(va_idx)
    np.savez(fpath, idx=va_idx, lp=lpk)
    log(f"fold {k}: finished in {(time.time() - t) / 60:.1f} min; held-out BA {ba(y[va_idx], lpk.argmax(1)):.4f} on {len(va_idx)} rows")
    del opt; gc.collect()
    if cuda:
        torch.cuda.empty_cache()

# ---------------- 2. put the folds together ----------------
done = [int(k) for k in sorted(set(fold)) if os.path.exists(os.path.join(a.out, f"fold{k}.npz"))]
if len(done) == len(set(fold)):
    lp = np.zeros((len(train), len(LABELS)), dtype=np.float32)
    for k in done:
        z = np.load(os.path.join(a.out, f"fold{k}.npz"))
        lp[z["idx"]] = z["lp"]
    save_lp(os.path.join(a.out, "ft_train_lp.npz"), lp)
    rep = dict(ba_finished_oof=round(ba(y, lp.argmax(1)), 4), args=vars(a), minutes_this_run=round((time.time() - T0) / 60, 1))
    if os.path.exists(base_path):
        rep["ba_start_4bit"] = round(ba(y, np.load(base_path)["lp"].argmax(1)), 4)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    log("ALL DONE:", json.dumps({k: v for k, v in rep.items() if k != "args"}))
    log(f"send these files: {a.out}/ft_train_lp.npz, {a.out}/base_train_lp.npz, {a.out}/report.json, {a.out}/log.txt")
else:
    log(f"folds done so far: {done}; run the same command again to continue")
