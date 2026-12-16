"""Family likelihood features: how natural each passage looks to an open model from the same company as some labels.

Idea: GLM and Kimi are read by their own open weights in the top pipelines (likelihood fusion). GPT, Gemini and Claude have
no open weights, but two of those companies publish open models: Google (Gemma) and OpenAI (gpt-oss). Text written by a
Gemini model may be unusually predictable to Gemma. A neutral reference model (Qwen3 base) is read too, so the
difference "Gemma minus reference" removes plain text difficulty.

Per passage and per scorer: token log-prob mean / std / quantiles, entropy, surprise minus entropy, log-rank, top-1 rate,
bits per character. One CSV per scorer; a finished scorer is skipped when the command is run again.

    python pc_family_lm.py --csv train.csv --out family_lm
    python pc_family_lm.py --csv train.csv --out family_lm --models gemma3_4b=google/gemma-3-4b-pt qwen3_17b=Qwen/Qwen3-1.7B-Base
Options: --bs 2 --max_len 384 --no4bit --cpu --limit 20 (code check)
"""
import argparse, gc, math, os, time
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", default="family_lm")
ap.add_argument("--models", nargs="+", default=["gemma3_4b=google/gemma-3-4b-pt", "qwen3_17b=Qwen/Qwen3-1.7B-Base"],
                help="name=hf_id_or_folder pairs; the first Qwen one is used as the neutral reference")
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--no4bit", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cuda = torch.cuda.is_available() and not a.cpu
DEV = torch.device("cuda:0" if cuda else "cpu")
DT = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32  # Gemma overflows in fp16
df = pd.read_csv(a.csv, dtype={"id": str})
df["text"] = df.text.fillna("")
if a.limit:
    df = df.iloc[: a.limit]
print(f"{len(df)} passages, device {DEV}", flush=True)


def load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    kw = dict(torch_dtype=DT, low_cpu_mem_usage=True)
    if cuda:
        kw["device_map"] = {"": 0}
        if not a.no4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)
    def get(cls):
        try:
            return cls.from_pretrained(path, use_kernels=False, **kw)  # no triton-only hub kernels (Windows)
        except TypeError:
            return cls.from_pretrained(path, **kw)
    try:
        m = get(AutoModelForCausalLM)
    except (ValueError, KeyError):  # some Gemma 3 sizes are registered as image-text models only
        from transformers import Gemma3ForConditionalGeneration
        m = get(Gemma3ForConditionalGeneration)
    return tok, m.eval()


def feats(lp, ent, rank, n_chars):
    """lp, ent, rank: 1-D arrays over the scored tokens of one passage"""
    s = lp + ent  # surprise below (or above) what the model itself expected
    q = np.quantile(lp, [0.1, 0.25, 0.5])
    return dict(n_tok=len(lp), lp_mean=lp.mean(), lp_std=lp.std(), lp_q10=q[0], lp_q25=q[1], lp_q50=q[2],
                ent_mean=ent.mean(), s_mean=s.mean(), s_std=s.std(), logrank_mean=np.log1p(rank).mean(),
                top1=(rank == 0).mean(), bpc=-lp.sum() / max(1, n_chars) / math.log(2))


for spec in a.models:
    name, path = spec.split("=", 1)
    out = os.path.join(a.out, f"features_{name}.csv")
    if os.path.exists(out):
        print(f"{name}: already done, skipped", flush=True)
        continue
    t0 = time.time()
    tok, model = load(path)
    print(f"{name}: loaded {path} in {time.time() - t0:.0f}s", flush=True)
    enc = tok(list(df.text), add_special_tokens=True, truncation=True, max_length=a.max_len)["input_ids"]
    order = np.argsort([len(e) for e in enc])
    rows = [None] * len(df)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    with torch.no_grad():
        for s in range(0, len(order), a.bs):
            b = order[s: s + a.bs]
            L = max(len(enc[i]) for i in b)
            x = torch.full((len(b), L), pad, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for r, i in enumerate(b):
                x[r, : len(enc[i])] = torch.tensor(enc[i]); att[r, : len(enc[i])] = 1
            logits = model(input_ids=x.to(DEV), attention_mask=att.to(DEV)).logits
            for r, i in enumerate(b):
                n = len(enc[i])
                lps, ents, ranks = [], [], []
                for c in range(0, n - 1, 64):  # in slices of 64 positions: a big vocabulary (Gemma: 262k) does not fit at once
                    z = logits[r, c: min(c + 64, n - 1)].float()  # predicts tokens c+1 ..
                    lsm = torch.log_softmax(z, -1)
                    tgt = x[r, c + 1: c + 1 + len(z)].to(DEV)
                    lp = lsm.gather(1, tgt[:, None])[:, 0]
                    ents.append((-(lsm.exp() * lsm).sum(-1)).cpu())
                    ranks.append((lsm > lp[:, None]).sum(-1).cpu())
                    lps.append(lp.cpu())
                    del z, lsm
                rows[i] = feats(torch.cat(lps).numpy(), torch.cat(ents).numpy(), torch.cat(ranks).numpy(), len(df.text.iloc[i]))
            del logits
            if cuda:
                torch.cuda.empty_cache()
            if (s // a.bs) % 200 == 0:
                done = s + len(b)
                el = time.time() - t0
                print(f"{name}: {done}/{len(df)}  {el / 60:.1f} min", flush=True)
    res = pd.DataFrame(rows)
    res.insert(0, "id", df.id.values)
    res.to_csv(out, index=False)
    print(f"{name}: done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
    del model; gc.collect()
    if cuda:
        torch.cuda.empty_cache()
print("ALL DONE: send the features_*.csv files in", os.path.abspath(a.out), flush=True)
