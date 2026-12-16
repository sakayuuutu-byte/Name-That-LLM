"""Score passages with our plan-B reader (reader_trainable.safetensors from reader/train_reader.py --suffix ...).

Same model as training: Qwen3-8B-Base cut to 24 layers, LoRA r16 on q/k/v/o/gate/up/down, six mean-pooled layers +
the last-token state after the question suffix. fp16 on GPU. With two GPUs, two worker processes each take half.

    python infer_reader.py --model_dir DIR --weights reader_trainable.safetensors --csv test.csv --labels_from train.csv --out lp.npz
    (--gpus 2 splits the rows over cuda:0 and cuda:1; --cpu --dtype bf16 --limit 4 is a slow local check)
Writes ids, lp (log-softmax), labels (sorted train labels, the training order; or --labels for a family reader).
Also used for the Mistral plan-B reader (same recipe) and the Gemini-only reader (pc_gemini_reader.py: --keep 36 is cut to
the model's 28 layers, --labels the four Gemini names; the number of classes is read from the weights).
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--labels_from", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--keep", type=int, default=24)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--suffix", default="\nQuestion: Which AI language model wrote this passage?\nAnswer:")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--gpus", type=int, default=1)
ap.add_argument("--shard", type=int, default=-1, help="internal: which half this worker scores")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--labels", default="", help="comma list of class names in head order (family readers)")
a = ap.parse_args()
T0 = time.time()

if a.gpus > 1 and a.shard < 0:  # parent: start one worker per GPU, then merge
    procs = []
    for g in range(a.gpus):
        cmd = [sys.executable, "-u", os.path.abspath(__file__)] + [x for x in sys.argv[1:]] + ["--shard", str(g)]
        procs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"reader workers failed: exit codes {codes}")
    parts = [np.load(f"{a.out}.part{g}.npz") for g in range(a.gpus)]
    df = pd.read_csv(a.csv, dtype={"id": str})
    if a.limit:
        df = df.iloc[: a.limit]
    lp = np.full((len(df), parts[0]["lp"].shape[1]), np.nan, dtype=np.float32)
    for z in parts:
        lp[z["rows"]] = z["lp"]
    assert np.isfinite(lp).all(), "some rows were not scored"
    np.savez(a.out, ids=df.id.astype(str).to_numpy().astype("U"), lp=lp, labels=parts[0]["labels"])
    for g in range(a.gpus):
        os.remove(f"{a.out}.part{g}.npz")
    print(f"[reader] {len(df)} rows scored on {a.gpus} GPUs in {time.time() - T0:.0f}s -> {a.out}", flush=True)
    sys.exit(0)

import torch, torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEV = torch.device("cpu" if a.cpu else "cuda:0")
DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
LABELS = a.labels.split(",") if a.labels else sorted(pd.read_csv(a.labels_from, usecols=["model"]).model.unique())
SD = load_file(a.weights)
NC = SD["head.weight"].shape[0]
assert NC == len(LABELS), f"head has {NC} classes, labels {len(LABELS)}"
df = pd.read_csv(a.csv, dtype={"id": str})
df["text"] = df.text.fillna("")
if a.limit:
    df = df.iloc[: a.limit]
rows = np.arange(len(df))
if a.shard >= 0:
    rows = rows[a.shard:: a.gpus]

tok = AutoTokenizer.from_pretrained(a.model_dir)
SUF = tok(a.suffix, add_special_tokens=False)["input_ids"] if a.suffix else []
ids = {r: t[: a.max_len] + SUF for r, t in zip(rows, tok(list(df.text.values[rows]), add_special_tokens=False)["input_ids"])}


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.zeros(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x.to(self.A.dtype) @ self.A.t() @ self.B.t()).to(x.dtype) * self.scale


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = AutoConfig.from_pretrained(a.model_dir)
        a.keep = min(a.keep, cfg.num_hidden_layers)
        cfg.num_hidden_layers = a.keep
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[: a.keep]
        kw = dict(config=cfg, torch_dtype=DT, low_cpu_mem_usage=True)
        if DEV.type == "cuda":
            kw["device_map"] = {"": 0}
        bb = AutoModel.from_pretrained(a.model_dir, **kw)
        for layer in bb.layers:
            for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for n in names:
                    setattr(parent, n, LoRA(getattr(parent, n)))
        bb.config.use_cache = False
        self.bb = bb
        H = bb.config.hidden_size
        self.pick = sorted({max(1, round(f * a.keep)) for f in (0.25, 0.40, 0.55, 0.70, 0.85)} | {a.keep})
        self.norms = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
        self.mix = nn.Parameter(torch.zeros(len(self.pick)))
        self.norms_last = nn.ModuleList(nn.LayerNorm(H) for _ in self.pick)
        self.mix_last = nn.Parameter(torch.zeros(len(self.pick)))
        self.head = nn.Linear(H * 2, NC)

    def forward(self, x, att, pm):
        hs = self.bb(input_ids=x, attention_mask=att, output_hidden_states=True).hidden_states
        m = pm.unsqueeze(-1).float()
        pooled = [(hs[k].float() * m).sum(1) / m.sum(1).clamp(min=1) for k in self.pick]
        z = sum(w * ln(p) for w, ln, p in zip(torch.softmax(self.mix, 0), self.norms, pooled))
        last = att.sum(1) - 1
        r = torch.arange(x.shape[0], device=x.device)
        zl = sum(w * ln(hs[k][r, last].float()) for w, ln, k in zip(torch.softmax(self.mix_last, 0), self.norms_last, self.pick))
        return self.head(torch.cat([z, zl], -1))


model = Reader()
sd = SD
own = {n for n, p in model.named_parameters() if n.startswith(("bb.layers",)) and n.endswith((".A", ".B"))} | \
      {n for n, _ in model.named_parameters() if not n.startswith("bb.")}
assert set(sd) == own, f"weights do not match the reader: {sorted(set(sd) ^ own)[:6]}"
for n, p in model.named_parameters():
    if n in sd:
        p.data = sd[n].float()
model.to(DEV).eval()
print(f"[reader shard {a.shard}] model ready in {time.time() - T0:.0f}s, {len(rows)} rows", flush=True)

order = sorted(rows, key=lambda r: len(ids[r]))
lp = np.zeros((len(rows), NC), dtype=np.float32)
pos = {r: k for k, r in enumerate(rows)}
with torch.no_grad(), torch.autocast(DEV.type, dtype=DT, enabled=DEV.type == "cuda"):
    for s in range(0, len(order), a.bs):
        b = order[s: s + a.bs]
        m = max(len(ids[r]) for r in b)
        x = torch.full((len(b), m), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((len(b), m), dtype=torch.long)
        pm = torch.zeros((len(b), m), dtype=torch.long)
        for i, r in enumerate(b):
            n = len(ids[r])
            x[i, :n] = torch.tensor(ids[r]); att[i, :n] = 1; pm[i, 1: n - len(SUF)] = 1
        out = torch.log_softmax(model(x.to(DEV), att.to(DEV), pm.to(DEV)).float(), -1).cpu().numpy()
        lp[[pos[r] for r in b]] = out
if a.shard >= 0:
    np.savez(f"{a.out}.part{a.shard}.npz", rows=rows, lp=lp, labels=np.array(LABELS))
else:
    np.savez(a.out, ids=df.id.astype(str).to_numpy().astype("U"), lp=lp, labels=np.array(LABELS))
print(f"[reader shard {a.shard}] done in {time.time() - T0:.0f}s", flush=True)
