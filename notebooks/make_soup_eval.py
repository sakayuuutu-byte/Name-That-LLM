"""Build notebooks/soup-eval.ipynb: does a 27B checkpoint soup beat e162 alone?

Loads the Qwen3.8-27B NF4 base once (the public r27_stage.py loader, copied verbatim from kozykappa's Apache-2.0
notebook) and attaches the three nischaydnk adapters (e142, e152, e162, CC0) as forward hooks at the same time.
MODE picks which LoRA delta is added: one checkpoint, or the soup = mean of the three deltas (= rank-48 LoRA) with the
mean head. Each batch is scored in all four modes, so a time limit still leaves paired results.
Eval: labelled public passages the readers may not have seen: markbarney/ntl-matched-passages-four-models (597, host
prompts) and haileycheng/name-that-llm-same-prompt-passages (998). Prints BA (over present labels) and log loss per
set and mode, plus the output ensemble of the three checkpoints as a reference. Writes soup_eval.json / soup_eval.npz.

    python notebooks/make_soup_eval.py BASE_PULL.json
"""
import json, sys
from pathlib import Path

base = json.loads(json.load(open(sys.argv[1]))["blob"]["source"])
stage = [("".join(c["source"])) for c in base["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("%%writefile r27_stage.py")]
assert len(stage) == 1

EVAL = r'''%%writefile soup_eval.py
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working")
import r27_stage as R

def find(owner, slug):
    for p in (Path("/kaggle/input/datasets") / owner / slug, Path("/kaggle/input") / slug, Path("/kaggle/input") / owner / slug):
        if p.is_dir():
            return p
    hits = [p for p in Path("/kaggle/input").rglob(slug) if p.is_dir()]
    assert hits, f"{owner}/{slug} not mounted"
    return hits[0]

T0 = time.time(); LIMIT_H = float(os.environ.get("SOUP_LIMIT_H", "6.5"))
wd = [p for p in Path("/kaggle/input").rglob("qwen38-offline-linux") if p.is_dir() and "name-that-llm-artifacts" in str(p)]
assert wd, "qwen38 wheels not mounted"
assets = wd[0].parent.parent
target = R.install_wheels(assets, Path("/kaggle/temp/py38"))
if not os.environ.get("_SOUP_REEXEC"):
    env = dict(os.environ, PYTHONPATH=str(target) + ((":" + os.environ["PYTHONPATH"]) if os.environ.get("PYTHONPATH") else ""),
               _SOUP_REEXEC="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.execve(sys.executable, [sys.executable, "-u", os.path.abspath(__file__)], env)

import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer
LABELS = R.LABELS_DEFAULT

# eval rows
mb = pd.read_csv(next(find("markbarney", "ntl-matched-passages-four-models").rglob("passages.csv")))
hc = pd.read_csv(next(find("haileycheng", "name-that-llm-same-prompt-passages").rglob("passages.csv")))
hc = hc[hc.passage_ok.astype(bool)]
ev = pd.concat([pd.DataFrame({"set": "markbarney", "text": mb.text, "label": mb.model}),
                pd.DataFrame({"set": "haileycheng", "text": hc.text, "label": hc.label})], ignore_index=True)
ev = ev[ev.label.isin(LABELS)].sample(frac=1.0, random_state=0).reset_index(drop=True)
y = np.array([LABELS.index(l) for l in ev.label])
R.log(f"eval rows {len(ev)}: " + str(ev.groupby("set").size().to_dict()))

ref = find("takasuh168", "qwen38-27b-nf4-name-that-llm")
if (ref / "base" / "config.json").is_file():   # same rule as r27_stage.main
    ref = ref / "base"
shards = [find("nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
R.preread(shards)
model = R.load_backbone(R.build_base(Path("/kaggle/temp/r27/base"), shards, ref))
adroot = [p for p in Path("/kaggle/input").rglob("e162_adapter") if p.is_dir()][0].parent
CK = ["e142", "e152", "e162"]
sts = []
for c in CK:
    d = adroot / f"{c}_adapter"
    cfg = json.loads((d / "adapter_config.json").read_text())
    assert int(cfg["r"]) == 16 and float(cfg["lora_alpha"]) == 32.0, cfg
    sts.append(load_file(str(d / "adapter_model.safetensors")))
scale = 32.0 / 16
MODE = {"m": 0}   # 0,1,2 = one checkpoint; 3 = soup
keys = sorted(k for k in sts[0] if k.endswith(".lora_A.weight"))
assert all(sorted(k for k in s if k.endswith(".lora_A.weight")) == keys for s in sts), "adapters differ in modules"
n = 0
for key in keys:
    name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.layers.", "model.language_model.layers.", 1).replace("base_model.model.model.", "model.", 1)
    mod = model.get_submodule(name)
    A = [s[key].to(mod.weight.device, torch.float16) for s in sts]
    B = [s[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float16) for s in sts]
    def hook(m, args, out, A=A, B=B):
        x = args[0].float(); k = MODE["m"]
        if k < 3:
            d = F.linear(F.linear(x, A[k].float()), B[k].float())
        else:
            d = sum(F.linear(F.linear(x, a.float()), b.float()) for a, b in zip(A, B)) / 3.0
        return (out.float() + scale * d).to(out.dtype)
    mod.register_forward_hook(hook); n += 1
heads = [s["base_model.model.score.weight"].to(model.score.weight.device, torch.float32) for s in sts]
heads.append(sum(heads) / 3.0)
del sts
R.log(f"{n} LoRA modules hooked x3, GPU mem {[round(torch.cuda.memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())]}")

tok = AutoTokenizer.from_pretrained(ref, local_files_only=True); tok.padding_side = "right"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
ids = tok(ev.text.astype(str).tolist(), add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
logits = np.full((4, len(ids), 18), np.nan, np.float32); done = np.zeros(len(ids), bool)
order = np.arange(len(ids)); bs = 4; i = 0
while i < len(order):
    if time.time() - T0 > LIMIT_H * 3600:
        R.log("time limit, stopping"); break
    idx = order[i:i + bs]
    with torch.inference_mode():
        batch = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt")
        inp, mask = batch.input_ids.to("cuda:0"), batch.attention_mask.to("cuda:0")
        for k in range(4):
            MODE["m"] = k
            h = model.model.language_model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            last = h[torch.arange(len(h), device=h.device), (mask.sum(1) - 1).to(h.device)]
            logits[k, idx] = F.linear(last.to(heads[k].device, torch.float32), heads[k]).cpu().numpy()
    done[idx] = True; i += len(idx)
    if i % 200 < bs:
        R.log(f"{i}/{len(order)} rows x4 modes, {(time.time() - T0) / 60:.0f} min")
np.savez("/kaggle/working/soup_eval.npz", logits=logits, y=y, done=done, set=ev.set.values.astype("U"))

def lsm(z):
    z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def ba(yt, yp):
    cl = np.unique(yt); return float(np.mean([(yp[yt == c] == c).mean() for c in cl]))
names = CK + ["soup"]
lp = {nm: lsm(logits[k].astype(np.float64)) for k, nm in enumerate(names)}
lp["output_ens"] = lsm(np.log(np.mean([np.exp(lp[c]) for c in CK], 0)))
res = {}
for s in ["markbarney", "haileycheng", "all"]:
    m = done & ((ev.set.values == s) if s != "all" else True)
    res[s] = {nm: dict(n=int(m.sum()), ba=round(ba(y[m], v[m].argmax(1)), 4), logloss=round(float(-v[m][np.arange(m.sum()), y[m]].mean()), 4))
              for nm, v in lp.items()}
    # paired bootstrap: soup - e162 BA
    rng = np.random.default_rng(0); r = np.flatnonzero(m); diffs = []
    for _ in range(300):
        b = rng.choice(r, len(r)); diffs.append(ba(y[b], lp["soup"][b].argmax(1)) - ba(y[b], lp["e162"][b].argmax(1)))
    res[s]["soup_minus_e162"] = dict(mean=round(float(np.mean(diffs)), 4), lo=round(float(np.percentile(diffs, 5)), 4), hi=round(float(np.percentile(diffs, 95)), 4))
json.dump(res, open("/kaggle/working/soup_eval.json", "w"), indent=1)
for s, v in res.items():
    print(f"== {s}")
    for nm, d in v.items():
        print(f"   {nm:16s} {d}")
R.log("SOUP EVAL DONE")
'''
cells = [
    {"cell_type": "markdown", "metadata": {}, "source": "# 27B checkpoint soup check (diagnostic only, never a submission)\n\nScores labelled public passages with nischaydnk's e142, e152, e162 adapters and their soup (mean LoRA delta, mean head). Loader code: kozykappa's Apache-2.0 r27_stage.py, copied verbatim."},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": stage[0].replace("%%writefile r27_stage.py", "%%writefile /kaggle/working/r27_stage.py", 1)},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": EVAL.replace("%%writefile soup_eval.py", "%%writefile /kaggle/working/soup_eval.py", 1)},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "import subprocess, sys\nr = subprocess.run([sys.executable, '-u', '/kaggle/working/soup_eval.py'])\nprint('exit', r.returncode)"},
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("soup-eval.ipynb"); out.write_text(json.dumps(nb, indent=1)); print("wrote", out)
