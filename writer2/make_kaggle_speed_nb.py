"""Build writer2/kaggle-writer2-speed.ipynb: checks that writer2's scoring runs on Kaggle's 2xT4 (4-bit, float16)
and measures its speed, with an untrained (zero) adapter. Diagnostic only: never select it for the competition.

    python writer2/make_kaggle_speed_nb.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
src = (R / "writer2.py").read_text()
c0 = "!pip -q install -U peft bitsandbytes 2>&1 | tail -1\n"
c1 = "%%writefile writer2.py\n" + src
c2 = r'''import glob, json, os, subprocess, sys, time
import kagglehub, torch
from peft import LoraConfig, get_peft_model
sys.argv = ['x']
import writer2 as W
t = time.time()
MDIR = os.path.dirname(glob.glob(os.path.join(kagglehub.model_download('mistral-ai/mistral/pyTorch/7b-v0.1-hf'), '**', 'config.json'), recursive=True)[0])
PLAN = glob.glob('/kaggle/input/**/plan.json', recursive=True)[0]
print(MDIR, PLAN, f'download {time.time() - t:.0f} s', flush=True)
m = W.load_model(MDIR, False, True, torch.float16)
m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, task_type='CAUSAL_LM',
                                 target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
AD = '/kaggle/working/zero_adapter'
m.save_pretrained(AD)
json.dump(W.CFG, open(os.path.join(AD, 'writer2.json'), 'w'))
del m; torch.cuda.empty_cache()
t = time.time()
ps = [subprocess.Popen([sys.executable, '-u', 'writer2.py', 'score', '--base', MDIR, '--adapter', AD, '--plan', PLAN,
                        '--out', f'/kaggle/working/speed_{k}.npz', '--shard', str(k), '--shards', '2', '--limit', '300'],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      for k in range(2)]
for k, p in enumerate(ps):
    out, _ = p.communicate()
    print(f'--- shard {k}', *[l for l in out.splitlines() if 'warn' not in l.lower()][-8:], sep='\n')
print(f'600 rows on 2 GPUs in {time.time() - t:.0f} s (including loading)', flush=True)
'''
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"cells": [code(c) for c in (c0, c1, c2)], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3",
      "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(R / "kaggle-writer2-speed.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", R / "kaggle-writer2-speed.ipynb")
