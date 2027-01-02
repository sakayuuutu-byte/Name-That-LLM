"""Build writer2/kaggle-writer2-train.ipynb: trains writer2 on Kaggle's 2xT4 (QLoRA, both GPUs), then scores the 1,753
fresh passages with it (one shard per GPU). Outputs in /kaggle/working: adapter/, fresh_w2_{0,1}.npz, train.log.
Diagnostic/training notebook only: never select it for the competition.

    python writer2/make_kaggle_train_nb.py [BUDGET_H]
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 5.5
src = (R / "writer2.py").read_text()
c0 = "!pip -q install -U peft bitsandbytes 2>&1 | tail -1\n"
c1 = "%%writefile writer2.py\n" + src
c2 = f'''import glob, os, subprocess, sys, time
MDIR = os.path.dirname([f for f in glob.glob('/kaggle/input/**/config.json', recursive=True) if 'mistral' in f.lower()][0])
DATA = glob.glob('/kaggle/input/**/writer2_data.parquet', recursive=True)[0]
PLAN = glob.glob('/kaggle/input/**/plan.json', recursive=True)[0]
AD, W = '/kaggle/working/adapter', '/kaggle/working'
print(MDIR, DATA, PLAN, flush=True)
t = time.time()
with open(f'{{W}}/train.log', 'w') as logf:
    p = subprocess.Popen(['torchrun', '--nproc_per_node', '2', 'writer2.py', 'train', '--base', MDIR, '--data', DATA,
                          '--out', AD, '--budget_h', '{BUDGET}', '--accum', '8'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
    for line in p.stdout:
        logf.write(line); logf.flush()
        if line.startswith('[') or 'Error' in line or 'error' in line[:40]:
            print(line, end='', flush=True)
print('train exit', p.wait(), f'{{(time.time() - t) / 3600:.2f}} h', flush=True)
'''
c3 = '''t = time.time()
ps = [subprocess.Popen([sys.executable, '-u', 'writer2.py', 'score', '--base', MDIR, '--adapter', AD, '--plan', PLAN,
                        '--out', f'{W}/fresh_w2_{k}.npz', '--shard', str(k), '--shards', '2'],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      for k in range(2)]
for k, p in enumerate(ps):
    out, _ = p.communicate()
    print(f'--- shard {k}', *[l for l in out.splitlines() if l.startswith('[') or 'Error' in l][-5:], sep='\\n')
print(f'scored in {(time.time() - t) / 60:.0f} min', flush=True)
'''
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"cells": [code(c) for c in (c0, c1, c2, c3)], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3",
      "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(R / "kaggle-writer2-train.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", R / "kaggle-writer2-train.ipynb", "budget", BUDGET)
