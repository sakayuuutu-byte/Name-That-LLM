"""Build writer2/colab-writer2.ipynb: trains our second writer on one Colab A100 and scores the fresh hold-out with it.
Results go to Google Drive (MyDrive/ntl/writer2_<run>/): the adapter, writer2.json and fresh_w2.npz (for cv/exp58).

    python writer2/make_colab_nb.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
src = (R / "writer2.py").read_text()

md0 = """# NTL second writer (plan B) on Colab — Mistral-7B

Trains our own class-tagged writer with the sibling-separating loss (docs/PLAN_B_WRITER_JA.md), then scores the 1,753 fresh
passages with it, loaded the way a Kaggle T4 will load it (4-bit, float16). Results: Google Drive `MyDrive/ntl/`.

**Before running**
1. *Runtime → Change runtime type → A100 GPU*.
2. Colab Secrets (key icon): `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`), with *Notebook access* on.
3. Set BUDGET_H in cell 1 if asked (pilot 1.0). Run all cells from top to bottom; keep the tab open.
"""
c_cfg = """# 1. Settings
RUN = 'pilot'        # folder name in Drive (same name = continue the same training)
TOTAL_H = 1.0        # planned training hours over all sessions (sets the learning-rate schedule; keep it fixed)
BUDGET_H = 1.0       # training hours in this session; if Colab disconnects, run all cells again: training resumes
SCORE = True         # score the 1,753 fresh passages after training
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""
c_drive = """# 2. Google Drive: results survive the end of the session
from google.colab import drive
drive.mount('/content/drive')
import os
OUT = f'/content/drive/MyDrive/ntl/writer2_{RUN}'
os.makedirs(OUT, exist_ok=True); print('results go to', OUT)
"""
c_auth = """# 3. Kaggle login from Colab Secrets (never printed) and libraries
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
!pip -q install -U kagglehub peft bitsandbytes
print('ready')
"""
c_data = """# 4. Data and the Mistral-7B base from Kaggle (about 10-15 minutes)
import kagglehub, glob, os, time
t = time.time()
D = kagglehub.dataset_download('sakayuya/ntl-writer2-data')
DATA, PLAN = os.path.join(D, 'writer2_data.parquet'), os.path.join(D, 'plan.json')
MDIR = kagglehub.model_download('mistral-ai/mistral/pyTorch/7b-v0.1-hf')
cfg = glob.glob(os.path.join(MDIR, '**', 'config.json'), recursive=True)
assert cfg and os.path.isfile(DATA) and os.path.isfile(PLAN)
MDIR = os.path.dirname(cfg[0])
print(DATA, PLAN, MDIR, f'{(time.time() - t) / 60:.1f} min', sep='\\n')
"""
c_script = "%%writefile writer2.py\n" + src
c_train = """# 5. Train. After about 20 steps a line "... s/step -> N of N planned steps" shows the speed; then eta lines.
# "true-best" = share of passages where the true tag already reads best among its siblings (should rise).
import subprocess, sys
AD = os.path.join(OUT, 'adapter')
p = subprocess.Popen([sys.executable, '-u', 'writer2.py', 'train', '--base', MDIR, '--data', DATA, '--out', AD,
                      '--budget_h', str(BUDGET_H), '--total_h', str(TOTAL_H), '--resume'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'warn' not in line.lower():
        print(line, end='')
print('exit', p.wait())
"""
c_score = """# 6. Score the 1,753 fresh passages, loaded as on a Kaggle T4 (4-bit, float16). About 15-25 minutes on an A100.
if SCORE:
  p = subprocess.Popen([sys.executable, '-u', 'writer2.py', 'score', '--base', MDIR, '--adapter', AD, '--plan', PLAN,
                      '--out', os.path.join(OUT, 'fresh_w2.npz')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  for line in p.stdout:
      if 'warn' not in line.lower():
          print(line, end='')
  print('exit', p.wait())
for f in sorted(os.listdir(OUT)):
    print(f)
"""
c_end = """# 7. Stop the GPU so it stops using compute units
from google.colab import runtime
runtime.unassign()
"""
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [{"cell_type": "markdown", "metadata": {}, "source": md0.splitlines(True)}] + [
    code(s) for s in (c_cfg, c_drive, c_auth, c_data, c_script, c_train, c_score, c_end)]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = R / "colab-writer2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
