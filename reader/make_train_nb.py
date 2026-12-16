"""Wrap reader/train_reader.py into a Kaggle notebook (2xT4, internet on, saved-version run = the training run).
    python reader/make_train_nb.py [--per_class N] [--budget_h H] [--exclude QUERY] [--prefix TEXT] [--suffix TEXT] [--tag NAME]
"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--per_class", type=int, default=3500); ap.add_argument("--budget_h", type=float, default=8.0)
ap.add_argument("--exclude", default=""); ap.add_argument("--tag", default="stage0"); ap.add_argument("--keep", type=int, default=24)
ap.add_argument("--prefix", default=""); ap.add_argument("--suffix", default="")
ap.add_argument("--pool_file", default="ntl_open_pool.parquet"); ap.add_argument("--model_match", default="/qwen-3/,/8b-base/", help="comma-separated substrings of the backbone config path"); ap.add_argument("--epochs", type=float, default=1.0)
a = ap.parse_args()
R = Path(__file__).resolve().parent
src = (R / "train_reader.py").read_text()
md = f"""# NTL own reader — {a.tag}
Stage-0 reproduction of the public reader recipe (siddhantrajhans, discussion 767293): backbone {a.model_match} cut to {a.keep} layers,
multi-layer pooled head, LoRA r16. Trained on Open Pool rows only (rows near a train prompt removed), evaluated on all 2,699
official train rows (never seen). Not a submission notebook."""
find = '''import glob, subprocess, sys
cfg = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if all(m in c.lower() for m in %r)]
pool = glob.glob("/kaggle/input/**/%s", recursive=True)
tr = glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True)
print(cfg, pool, tr)
import os
args = ["--model_dir", os.path.dirname(cfg[0]), "--pool", pool[0], "--train_csv", tr[0], "--out", "/kaggle/working/reader",
        "--keep", "%d", "--per_class", "%d", "--budget_h", "%s", "--epochs", "%s"] + (["--exclude", %r] if %r else []) + (["--prefix", %r] if %r else []) + (["--suffix", %r] if %r else [])
r = subprocess.run(["torchrun", "--nproc_per_node", "2", "train_reader.py"] + args)
print("exit", r.returncode)''' % (a.model_match.split(","), a.pool_file, a.keep, a.per_class, a.budget_h, a.epochs, a.exclude, a.exclude, a.prefix, a.prefix, a.suffix, a.suffix)
cells = [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ("%%writefile train_reader.py\n" + src).splitlines(True)},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": find.splitlines(True)}]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = R / f"ntl-reader-{a.tag}.ipynb"; out.write_text(json.dumps(nb, indent=1)); print("wrote", out)
