"""Build notebooks/robust-27b-soup.ipynb: robust-27b with the 27B reader replaced by a checkpoint soup.

Soup = mean of nischaydnk's e142, e152, e162 LoRA deltas (same r16/alpha32 config) and the mean of their score heads.
Implemented exactly as a rank-48 LoRA: A = [A142; A152; A162], B = [B142, B152, B162] / 3, so one forward pass costs
the same as e162 alone. Diagnostic (cv/RESULTS.md, 2026-12-21): soup >= e162 on both labelled sets, +0.024 BA on the
off-distribution set, log loss 1.25 -> 0.82. Nothing else changes (27B blend weight kept). If the e142/e152 folders
are not found next to e162, it logs SOUP FALLBACK and runs e162 alone, so the run never fails on this.

    python notebooks/make_soup27.py
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
nb = json.loads((here / "robust-27b.ipynb").read_text())
src = lambda c: "".join(c["source"])

OLD = ('    r, scale = int(cfg["r"]), float(cfg["lora_alpha"]) / int(cfg["r"])\n'
       '    st = load_file(str(folder / "adapter_model.safetensors"))\n'
       '    n = 0\n'
       '    for key in sorted(k for k in st if k.endswith(".lora_A.weight")):\n'
       '        name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.layers.", "model.language_model.layers.", 1).replace("base_model.model.model.", "model.", 1)\n'
       '        mod = model.get_submodule(name)\n'
       '        a = st[key].to(mod.weight.device, torch.float32)\n'
       '        b = st[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float32)\n'
       '        assert a.shape == (r, mod.in_features) and b.shape == (mod.out_features, r), name\n'
       '        mod.register_forward_hook(lambda m, args, out, a=a, b=b:\n'
       '            (out.float() + scale * F.linear(F.linear(args[0].float(), a), b)).to(out.dtype))\n'
       '        n += 1\n'
       '    head = st["base_model.model.score.weight"].to(model.score.weight.device, torch.float32)\n')
NEW = ('    r, scale = int(cfg["r"]), float(cfg["lora_alpha"]) / int(cfg["r"])\n'
       '    # robust-27b-soup: mean of the e142/e152/e162 deltas and heads (= rank-3r LoRA with B / 3)\n'
       '    sibs = []\n'
       '    for root in (folder.parent, folder.parent.parent):\n'
       '        cand = [root / f"{c}_adapter" for c in ("e142", "e152", "e162")]\n'
       '        cand = [(d / "adapter") if (d / "adapter" / "adapter_config.json").is_file() else d for d in cand]\n'
       '        if all((d / "adapter_model.safetensors").is_file() for d in cand):\n'
       '            sibs = cand; break\n'
       '    sts = []\n'
       '    for d in sibs:\n'
       '        c2 = json.loads((d / "adapter_config.json").read_text())\n'
       '        if int(c2["r"]) == r and float(c2["lora_alpha"]) / int(c2["r"]) == scale:\n'
       '            sts.append(load_file(str(d / "adapter_model.safetensors")))\n'
       '    if len(sts) != 3:\n'
       '        log(f"SOUP FALLBACK: e162 alone (found {[str(d) for d in sibs]})")\n'
       '        sts = [load_file(str(folder / "adapter_model.safetensors"))]\n'
       '    else:\n'
       '        log(f"SOUP: {len(sts)} checkpoints {[d.name if d.name != \'adapter\' else d.parent.name for d in sibs]}")\n'
       '    st = sts[0]\n'
       '    k_n = len(sts)\n'
       '    n = 0\n'
       '    for key in sorted(k for k in st if k.endswith(".lora_A.weight")):\n'
       '        name = key.removesuffix(".lora_A.weight").replace("base_model.model.model.layers.", "model.language_model.layers.", 1).replace("base_model.model.model.", "model.", 1)\n'
       '        mod = model.get_submodule(name)\n'
       '        assert all(s[key].shape == (r, mod.in_features) for s in sts), name\n'
       '        a = torch.cat([s[key].float() for s in sts], 0)\n'
       '        b = torch.cat([s[key.replace(".lora_A.", ".lora_B.")].float() for s in sts], 1) / k_n\n'
       '        if k_n > 1:  # fp16 storage keeps GPU memory at 1.5x of one fp32 adapter (as in the soup diagnostic)\n'
       '            a, b = a.to(mod.weight.device, torch.float16), b.to(mod.weight.device, torch.float16)\n'
       '        else:\n'
       '            a, b = a.to(mod.weight.device), b.to(mod.weight.device)\n'
       '        assert a.shape == (k_n * r, mod.in_features) and b.shape == (mod.out_features, k_n * r), name\n'
       '        mod.register_forward_hook(lambda m, args, out, a=a, b=b:\n'
       '            (out.float() + scale * F.linear(F.linear(args[0].float(), a.float()), b.float())).to(out.dtype))\n'
       '        n += 1\n'
       '    head = sum(s["base_model.model.score.weight"].to(model.score.weight.device, torch.float32) for s in sts) / k_n\n'
       '    del sts\n')
hits = [c for c in nb["cells"] if c["cell_type"] == "code" and OLD in src(c)]
assert len(hits) == 1 and src(hits[0]).count(OLD) == 1
hits[0]["source"] = src(hits[0]).replace(OLD, NEW)
md = nb["cells"][0]
md["source"] = src(md).replace("# NTL robust 27B (private copy)", "# NTL robust 27B soup (private copy)") + (
    "\n\nSecond change: the 27B reader uses the mean (soup) of nischaydnk's e142, e152 and e162 adapters and heads.")
(here / "robust-27b-soup.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote robust-27b-soup.ipynb")
