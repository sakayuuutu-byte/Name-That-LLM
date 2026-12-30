"""Build the Colab notebook that trains the Gemini 3.7 vs 3.8 pair reader (Qwen3-8B-Base, 4-bit + LoRA).
    python reader/make_colab_pair_nb.py   ->  reader/colab-gemini-pair.ipynb
Data: Open Pool prompt groups answered by both models (reader/make_pair_set.py); train.csv is never trained on, so
the predictions on its rows are an honest check. Gate: AUC on the host's 3.7 vs 3.8 rows must beat 0.713 (the
0.780-line stack); otherwise stop. Results go to Google Drive: MyDrive/ntl/gemini_pair/.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
set_src = (R / "make_pair_set.py").read_text()
rd_src = (R / "pc_gemini_reader.py").read_text()

md0 = """# NTL pair reader on Colab: Gemini 3.7 Flash vs 3.8 Flash (Qwen3-8B-Base)

Learns only to tell **gemini-3.7-flash** from **gemini-3.8-flash**, from Open Pool prompts that both models answered
(one passage of each per prompt, Vertex routes, no Kaggle-proxy rows). The competition's train.csv is never trained on.
Results go to Google Drive: `MyDrive/ntl/gemini_pair/`.

**Before running**
1. *Runtime → Change runtime type → L4 GPU* (cheaper; about 1.5 h) or *A100* (faster; about 40 min).
2. Colab Secrets (key icon on the left): `KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`, with *Notebook access* on.
3. Run the cells from top to bottom. Keep the tab open until the last cell has finished.
4. Send back `report.json` and `gemini_train_lp.npz` from the Drive folder.
"""
c_gpu = """# 1. Which GPU did we get?
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install -U bitsandbytes kagglehub
"""
c_drive = """# 2. Google Drive: results are written there, so they survive the end of the session
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/ntl/gemini_pair'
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
print('Kaggle credentials set')
"""
c_data = """# 4. Data from Kaggle (train.csv and the Open Pool, a few minutes)
import kagglehub, time
t = time.time()
TRAIN = kagglehub.competition_download('name-that-llm', path='train.csv')
POOL = kagglehub.dataset_download('crtproduction/name-that-llm-open-pool', path='ntl_open_pool.parquet')
print(TRAIN, POOL, f'{(time.time() - t) / 60:.1f} min', sep='\\n')
"""
c_set = "%%writefile make_pair_set.py\n" + set_src
c_build = """# 5. Matched 3.7 / 3.8 training set (one passage of each model per prompt)
!python make_pair_set.py "$POOL" "$TRAIN" pair3738.parquet 5000
"""
c_rd = "%%writefile pair_reader.py\n" + rd_src
c_run = """# 6. Train and score (the backbone downloads from Hugging Face the first time, ~16 GB).
# A re-run after a disconnect keeps the finished training (weights are saved in Drive).
import subprocess, sys
args = ['--model', 'Qwen/Qwen3-8B-Base', '--pool', 'pair3738.parquet', '--train_csv', TRAIN, '--out', OUT,
        '--labels', 'gemini-3.7-flash,gemini-3.8-flash', '--keep', '36', '--max_len', '384',
        '--bs', '8', '--accum', '2', '--lr', '1e-4', '--epochs', '2']
p = subprocess.Popen([sys.executable, '-u', 'pair_reader.py'] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'warn' not in line.lower():
        print(line, end='')
print('exit', p.wait())
"""
c_done = """# 7. Result: the pair AUC on the host's rows must beat 0.713 to continue
import json, os
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
print(json.dumps({k: v for k, v in json.load(open(os.path.join(OUT, 'report.json'))).items() if k != 'args'}, indent=1))
"""
c_end = """# 8. Stop the GPU so it stops using compute units
from google.colab import runtime
runtime.unassign()
"""
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [{"cell_type": "markdown", "metadata": {}, "source": md0.splitlines(True)}] + \
        [code(s) for s in (c_gpu, c_drive, c_auth, c_data, c_set, c_build, c_rd, c_run, c_done, c_end)]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = R / "colab-gemini-pair.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
