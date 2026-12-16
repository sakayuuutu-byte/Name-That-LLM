"""Build the Google Colab notebook that trains a reader on one Colab GPU (A100), results saved to Google Drive.
    python reader/make_colab_nb.py   ->  reader/colab-mistral-planb.ipynb
Same recipe as reader/ntl-reader-mistral-planb.ipynb (plan B, Kimi reasoning-high rule), backbone Mistral-7B-v0.1 from
Kaggle Models; one GPU, so batch 8 x accumulation 4 = the 32 passages per step of the 2xT4 runs.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
src = (R / "train_reader.py").read_text()
SUFFIX = "\nQuestion: Which AI language model wrote this passage?\nAnswer:"
EXCLUDE = 'model == "kimi-k3" and gen_reasoning != "high"'

md0 = """# NTL reader on Colab — Mistral-7B, plan B

Trains our reader with a **Mistral-7B** backbone (not Qwen): Open Pool rows only, then scores all 2,699 official train rows
(never seen in training). Results go to Google Drive: `MyDrive/ntl/mistral_planb/`.

**Before running**
1. *Runtime → Change runtime type → A100 GPU*.
2. Colab Secrets (key icon on the left): add your Kaggle API credentials, with *Notebook access* switched on —
   either `KAGGLE_API_TOKEN` (new-style token), or `KAGGLE_USERNAME` and `KAGGLE_KEY` (from kaggle.json).
3. Run the cells from top to bottom. Keep this browser tab open until the last cell has finished.
"""
c_gpu = """# 1. Which GPU did we get? (should be A100)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""
c_drive = """# 2. Google Drive: results are written there, so they survive the end of the session
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/ntl/mistral_planb'
import os; os.makedirs(OUT, exist_ok=True); print('results go to', OUT)
"""
c_auth = """# 3. Kaggle login from Colab Secrets (the values are never printed)
import os
from google.colab import userdata
def secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None
if secret('KAGGLE_API_TOKEN'):
    os.environ['KAGGLE_API_TOKEN'] = secret('KAGGLE_API_TOKEN')
elif secret('KAGGLE_USERNAME') and secret('KAGGLE_KEY'):
    os.environ['KAGGLE_USERNAME'] = secret('KAGGLE_USERNAME'); os.environ['KAGGLE_KEY'] = secret('KAGGLE_KEY')
else:
    raise SystemExit('Add KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in Colab Secrets and allow notebook access')
!pip -q install -U kagglehub
print('Kaggle credentials set')
"""
c_data = """# 4. Data and backbone from Kaggle (about 10-15 minutes: the model is ~15 GB)
import kagglehub, glob, os, time
t = time.time()
TRAIN = kagglehub.competition_download('name-that-llm', path='train.csv')
POOL = kagglehub.dataset_download('crtproduction/name-that-llm-open-pool', path='ntl_open_pool.parquet')
MDIR = kagglehub.model_download('mistral-ai/mistral/pyTorch/7b-v0.1-hf')
cfg = glob.glob(os.path.join(MDIR, '**', 'config.json'), recursive=True)
assert cfg, f'no config.json under {MDIR}'
MDIR = os.path.dirname(cfg[0])
print(TRAIN, POOL, MDIR, f'{(time.time() - t) / 60:.1f} min', sep='\\n')
"""
c_script = "%%writefile train_reader.py\n" + src
c_run = f"""# 5. Train (one GPU: batch 8 x accumulation 4 = 32 passages per step, as on Kaggle's 2xT4).
# About 3 minutes in, a line "... s/step -> N of N planned steps" shows the speed; the following lines show the time left (eta).
import subprocess, sys
args = ['--model_dir', MDIR, '--pool', POOL, '--train_csv', TRAIN, '--out', OUT,
        '--keep', '24', '--per_class', '3500', '--budget_h', '3.0', '--epochs', '1.0', '--bs', '8', '--accum', '4',
        '--exclude', {EXCLUDE!r}, '--suffix', {SUFFIX!r}]
p = subprocess.Popen([sys.executable, '-u', 'train_reader.py'] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'warn' not in line.lower():
        print(line, end='')
print('exit', p.wait())
"""
c_done = """# 6. What was saved (send train_lp.npz and report.json; keep reader_trainable.safetensors in Drive)
import json, os
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
rep = json.load(open(os.path.join(OUT, 'report.json')))
print({k: rep[k] for k in ('ba_on_train', 'steps', 'passages', 'minutes')})
"""
c_end = """# 7. Stop the GPU so it stops using compute units (Runtime -> Disconnect and delete runtime does the same)
from google.colab import runtime
runtime.unassign()
"""
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [{"cell_type": "markdown", "metadata": {}, "source": md0.splitlines(True)}] + [code(s) for s in (c_gpu, c_drive, c_auth, c_data, c_script, c_run, c_done, c_end)]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = R / "colab-mistral-planb.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
