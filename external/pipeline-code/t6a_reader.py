#!/usr/bin/env python3
# Adapted from tarunnn123's notebook ntl-27b-reader-on-2x-t4-run-6a-closest (version 3), released under Apache-2.0.
# Changes: the notebook's cells 1 to 4 (offline wheels, the T4-safe gated delta rule, the NF4 base with the LoRA hooks,
# scoring) are copied verbatim; the settings cell and the end are changed so that the script takes test.csv, out.npy and an
# optional rows.npy on the command line, and T6A_LIMIT_S sets a soft time limit after which the remaining passages are
# marked unscored in out_ok.npy. It runs the public reader tarunnn123/ntl-run6a-closest-fold0 as the late member of d9t.
import gc, glob, json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
T0 = time.time()
MAX_LEN = 512
BATCH = 4
DRY_RUN = False
TIME_LIMIT_H = float(os.environ.get("T6A_LIMIT_S", "1e9")) / 3600
LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
          "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3",
          "qwen3.8-max"]
INPUT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
TEMP = Path(os.environ.get("NTL_TEMP", "/kaggle/temp"))
def log(*a):
    print(f"[t6a {(time.time() - T0) / 60:5.1f} min]", *a, flush=True)
def dataset(owner, slug):
    for p in (INPUT / "datasets" / owner / slug, INPUT / slug):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Attach the dataset {owner}/{slug} (Add Input).")
ADAPTER = next(p for p in (dataset("tarunnn123", "ntl-run6a-closest-fold0") / d for d in ("", "adapter"))
               if (p / "adapter_config.json").is_file())

# ---- cell 1
# transformers with the Qwen3.8 (qwen3_5) architecture, from offline wheels, ahead of the image's own copy
if not DRY_RUN:
    wheels = sorted(map(str, dataset("lightningv08", "ntl-olmo2-native24-final-inference-assets").glob("**/qwen38-offline-linux/*.whl")))
    assert len(wheels) >= 6, f"expected the qwen38-offline-linux wheels, found {len(wheels)}"
    PY38 = TEMP / "py38"
    if not (PY38 / "transformers").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                        "--quiet", "--target", str(PY38), *wheels], check=True)
    sys.path.insert(0, str(PY38))
    import torch
    import torch.nn.functional as F
    import transformers
    import bitsandbytes
    assert transformers.__file__.startswith(str(PY38)), "restart the kernel: an older transformers was already imported"
    assert torch.cuda.device_count() == 2, f"this notebook needs the 2x T4 accelerator, found {torch.cuda.device_count()} GPUs"
    log(f"torch {torch.__version__} | transformers {transformers.__version__} | bitsandbytes {bitsandbytes.__version__} | "
        f"{len(wheels)} wheels")

# ---- cell 2
if not DRY_RUN:
    import torch
    from torch.nn import functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm


def triangular_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        identity = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        coefficient = identity - attn.float()
        identity = identity.expand_as(coefficient)
        attn = torch.linalg.solve_triangular(coefficient, identity,
                                             upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state

# ---- cell 3
def preread(paths, workers=8, part=256 << 20, chunk=16 << 20):
    """Read the shards once in parallel byte ranges, so that loading reads from the page cache. A fresh input is
    slow to read lazily; this took the 27B load from about 12 min to about 4 in our runs. Never fatal."""
    def read(job):
        path, off, n = job
        done = 0
        with open(path, "rb", buffering=0) as f:
            f.seek(off)
            while done < n:
                b = f.read(min(chunk, n - done))
                if not b:
                    break
                done += len(b)
        return done
    t = time.time()
    try:
        jobs = [(p, off, min(part, p.stat().st_size - off)) for p in paths for off in range(0, p.stat().st_size, part)]
        with ThreadPoolExecutor(workers) as ex:
            total = sum(ex.map(read, jobs))
        log(f"pre-read {total / 1e9:.1f} GB of NF4 shards in {time.time() - t:.0f} s")
    except Exception as e:
        log(f"pre-read skipped: {e!r}")


def build_base(folder):
    """A folder from_pretrained can read: links to the four NF4 shards, an index built from their headers, the config."""
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for path in SHARDS:
        with path.open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        keys = set(header) - {"__metadata__"}
        assert not keys & weight_map.keys()
        weight_map.update(dict.fromkeys(keys, path.name))
        if not (folder / path.name).exists():
            (folder / path.name).symlink_to(path)
    assert "model.language_model.embed_tokens.weight" in weight_map and not any("visual." in k for k in weight_map)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (folder / "config.json").write_bytes((REFERENCE / "config.json").read_bytes())
    return folder


def load_backbone(folder):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    parent = AutoModelForSequenceClassification._model_mapping[type(cfg)]

    class TextOnly(parent):                     # the checkpoint has no vision tower, so don't build one
        def __init__(self, config):
            super().__init__(config)
            del self.model.visual

    device_map = {"model.language_model.embed_tokens": 0, "model.language_model.rotary_emb": 0,
                  "model.language_model.norm": 1, "score": 1}
    device_map.update({f"model.language_model.layers.{i}": int(i >= 30) for i in range(64)})
    qwen.FusedRMSNormGated = None               # the fused kernel needs a newer GPU than the T4
    model, info = TextOnly.from_pretrained(folder, config=cfg, local_files_only=True, device_map=device_map,
                                           dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True)
    assert model.is_loaded_in_4bit, "the base did not load in 4 bits"
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), str(info)[:1000]
    model.eval().requires_grad_(False)
    for layer in model.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.causal_conv1d_fn = None                                  # plain PyTorch convolution
            layer.linear_attn.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
    return model


def attach_adapter(model, folder):
    """LoRA as forward hooks: output + scale * (x A^T) B^T on every adapted linear layer, in float32.
    Returns the 18-way head [18, 5120] and the number of adapted layers."""
    from safetensors.torch import load_file
    cfg = json.loads((folder / "adapter_config.json").read_text())
    assert cfg["labels"] == LABELS and cfg["task_type"] == "SEQ_CLS"
    r, scale = int(cfg["r"]), float(cfg["lora_alpha"]) / int(cfg["r"])
    st = load_file(str(folder / "adapter_model.safetensors"))
    n = 0
    for key in sorted(k for k in st if k.endswith(".lora_A.weight")):
        name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.", "model.", 1)
        mod = model.get_submodule(name)
        a = st[key].to(mod.weight.device, torch.float32)
        b = st[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float32)
        assert a.shape == (r, mod.in_features) and b.shape == (mod.out_features, r), name
        mod.register_forward_hook(lambda m, args, out, a=a, b=b:
                                  (out.float() + scale * F.linear(F.linear(args[0].float(), a), b)).to(out.dtype))
        n += 1
    head = st["base_model.model.score.weight"].to(model.score.weight.device, torch.float32)
    assert head.shape[0] == 18 and torch.isfinite(head).all()
    return head, n


if DRY_RUN:
    tok = None
else:
    from transformers import AutoTokenizer
    SHARDS = [dataset("nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    REFERENCE = dataset("takasuh168", "qwen38-27b-nf4-name-that-llm") / "base"     # config.json and the tokenizer
    preread(SHARDS)
    model = load_backbone(build_base(TEMP / "qwen38-27b-nf4-text"))
    HEAD, n_hooks = attach_adapter(model, ADAPTER)
    tok = AutoTokenizer.from_pretrained(REFERENCE, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    log(f"27B (NF4) + adapter ready: {n_hooks} LoRA layers, GPU memory "
        f"{[round(torch.cuda.memory_allocated(d) / 2**30, 1) for d in range(2)]} GiB")

# ---- cell 4
def tokenize(texts):
    if DRY_RUN:
        return [[0] * min(max(len(t.split()), 1), MAX_LEN) for t in texts]
    ids = tok(list(texts), add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
    return [x or [tok.eos_token_id] for x in ids]           # an empty text still gets one token


def forward(batch_ids):
    if DRY_RUN:
        return np.random.default_rng(len(batch_ids[0])).normal(0, 3, (len(batch_ids), 18)).astype(np.float32)
    with torch.inference_mode():
        batch = tok.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
        ids, mask = batch.input_ids.to("cuda:0"), batch.attention_mask.to("cuda:0")
        hidden = model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(hidden), device=hidden.device), (mask.sum(1) - 1).to(hidden.device)]
        return F.linear(last.to(HEAD.device, torch.float32), HEAD).cpu().numpy()   # the last real token, 18 logits


def score(texts, what):
    """18 logits per text (LABELS order) and which texts were scored before the time limit."""
    ids = tokenize(texts)
    order = np.argsort([-len(x) for x in ids], kind="stable")      # longest first: memory trouble shows up early
    logits = np.zeros((len(ids), 18), np.float32)
    scored = np.zeros(len(ids), bool)
    bs, i, t, shown = BATCH, 0, time.time(), time.time()
    while i < len(order):
        if time.time() - T0 > TIME_LIMIT_H * 3600:
            log(f"{what}: time limit reached, {len(order) - i:,} passages left unscored")
            break
        idx = order[i:i + bs]
        try:
            logits[idx] = forward([ids[j] for j in idx])
        except Exception as e:
            if DRY_RUN or not isinstance(e, torch.cuda.OutOfMemoryError) or bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log(f"{what}: out of GPU memory, batch size now {bs}")
            continue
        scored[idx] = True
        i += len(idx)
        if time.time() - shown > 120 or i == len(order):
            rate = (time.time() - t) / i
            log(f"{what}: {i:,}/{len(order):,} passages | {rate:.2f} s each | about {rate * (len(order) - i) / 60:.0f} min left")
            shown = time.time()
    bad = scored & ~np.isfinite(logits).all(1)
    if bad.any():
        log(f"{what}: {bad.sum()} passages gave non-finite scores; they are treated as unscored")
        scored &= ~bad
        logits[bad] = 0
    return logits, scored


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

if __name__ == "__main__":
    te = pd.read_csv(sys.argv[1], dtype={"id": str}); texts = te["text"].fillna("").tolist()
    if len(sys.argv) > 3:
        texts = [texts[i] for i in np.load(sys.argv[3])]
    logits, ok = score(texts, "reader")
    np.save(sys.argv[2], logits); np.save(sys.argv[2][:-4] + "_ok.npy", ok)
    log("T6A_READER_DONE", int(ok.sum()), "of", len(ok))
