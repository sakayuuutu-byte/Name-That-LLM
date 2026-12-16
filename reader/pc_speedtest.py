"""PC GPU speed test for the reader (same shape as reader/train_reader.py, 4-bit backbone for small GPUs).

Measures seconds per training passage and peak GPU memory, then estimates one epoch
(62,976 passages, the size of our Kaggle runs). No competition data needed: inputs are
random tokens of full length, so the estimate is on the safe (slow) side.

Examples (Windows PowerShell or any shell):
    python pc_speedtest.py --model Qwen/Qwen3-1.7B-Base            # small model: checks the setup
    python pc_speedtest.py --model Qwen/Qwen3-8B-Base               # the real backbone, 4-bit
    python pc_speedtest.py --model C:\\models\\Qwen3-8B-Base          # a local folder also works
Options: --keep 24 --max_len 384 --bs 4 --steps 15 --no4bit --cpu (CPU only for a code check)
"""
import argparse, gc, math, os, time, sys
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import torch, torch.nn as nn, torch.nn.functional as Fn
from transformers import AutoConfig, AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B-Base")
ap.add_argument("--keep", type=int, default=24)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--steps", type=int, default=15)
ap.add_argument("--no4bit", action="store_true")
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()

EPOCH = 62976
cuda = torch.cuda.is_available() and not a.cpu
DEV = torch.device("cuda:0" if cuda else "cpu")
DT = torch.float16 if cuda else torch.float32
print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
if cuda:
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  memory {p.total_memory / 2**30:.1f} GB")
elif not a.cpu:
    sys.exit("No CUDA GPU visible to PyTorch. Install the CUDA build of PyTorch (see the guide), or pass --cpu for a code check.")


class LoRA(nn.Module):  # same adapter as train_reader.py
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=DEV))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=DEV))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x.to(self.A.dtype) @ self.A.t() @ self.B.t()).to(x.dtype) * self.scale


cfg = AutoConfig.from_pretrained(a.model)
a.keep = min(a.keep, cfg.num_hidden_layers)
cfg.num_hidden_layers = a.keep
if getattr(cfg, "layer_types", None):
    cfg.layer_types = cfg.layer_types[: a.keep]
kw = dict(config=cfg, torch_dtype=DT, low_cpu_mem_usage=True)
if cuda:
    kw["device_map"] = {"": 0}
    if not a.no4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)
t0 = time.time()
print(f"loading {a.model} (first {a.keep} layers, {'4-bit' if cuda and not a.no4bit else ('fp16' if cuda else 'fp32 on CPU')}) ... the first run downloads it")
try:  # newer transformers may swap in downloaded "hub kernels" that need triton (missing on Windows): keep plain PyTorch
    bb = AutoModel.from_pretrained(a.model, use_kernels=False, **kw)
except TypeError:
    bb = AutoModel.from_pretrained(a.model, **kw)
print(f"loaded in {time.time() - t0:.0f}s")
for q in bb.parameters():
    q.requires_grad_(False)
for layer in bb.layers:
    for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
        for n in names:
            setattr(parent, n, LoRA(getattr(parent, n)))  # only A, B are new; the 4-bit base stays put
bb.config.use_cache = False
bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
bb.enable_input_require_grads()
bb.train()  # gradient checkpointing only acts in training mode (from_pretrained returns eval mode)
H = bb.config.hidden_size
head = nn.Linear(H, 18).to(DEV)
params = [q for q in bb.parameters() if q.requires_grad] + list(head.parameters())
print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f} M parameters")
opt = torch.optim.AdamW(params, lr=1e-4)
gc.collect()


def step(bs):
    x = torch.randint(1000, cfg.vocab_size - 1000, (bs, a.max_len), device=DEV)
    att = torch.ones_like(x)
    with torch.autocast(DEV.type, dtype=DT, enabled=cuda):
        h = bb(input_ids=x, attention_mask=att).last_hidden_state
        loss = Fn.cross_entropy(head(h.float().mean(1)), torch.randint(0, 18, (bs,), device=DEV))
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)


bs = a.bs
while True:  # find a batch size that fits
    try:
        if cuda:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        step(bs)
        break
    except Exception as e:  # on Windows an OOM can surface as AcceleratorError instead of OutOfMemoryError
        if "out of memory" not in str(e).lower():
            raise
        opt.zero_grad(set_to_none=True); gc.collect()
        if bs == 1:
            sys.exit("Out of GPU memory even with batch size 1. Try --max_len 256 or --keep 16, and close other apps.")
        bs //= 2
        print(f"out of memory -> retrying with batch size {bs}")
print(f"batch size {bs} fits; measuring {a.steps} steps (the first ones are warm-up) ...")
times = []
for i in range(a.steps):
    if cuda:
        torch.cuda.synchronize()
    t = time.time(); step(bs)
    if cuda:
        torch.cuda.synchronize()
    times.append(time.time() - t)
    print(f"  step {i + 1}/{a.steps}: {times[-1]:.2f}s")
w = times[len(times) // 3:]  # drop warm-up
sps = sum(w) / len(w) / bs
print("=" * 60)
print(f"RESULT model={a.model} keep={a.keep} max_len={a.max_len} 4bit={cuda and not a.no4bit} batch={bs}")
print(f"RESULT {sps:.3f} s per passage -> one epoch ({EPOCH} passages) about {sps * EPOCH / 3600:.1f} h")
if cuda:
    print(f"RESULT peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("(Kaggle 2xT4 for reference: 0.206 s per passage, 3.6 h per epoch)")
