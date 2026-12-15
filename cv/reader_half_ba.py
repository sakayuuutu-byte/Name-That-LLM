"""BA of reader train_lp.npz files on all host train rows and on host half B (the half the host-like selection never saw).
    python cv/reader_half_ba.py host_halves.csv train.csv NAME=path/train_lp.npz ...
"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA
h = pd.read_csv(sys.argv[1]); tr = pd.read_csv(sys.argv[2]).merge(h[["id", "half"]], on="id")
for arg in sys.argv[3:]:
    name, path = arg.split("=", 1); z = np.load(path, allow_pickle=False)
    pos = {str(i): k for k, i in enumerate(z["ids"])}; lab = list(z["labels"])
    pred = np.array(lab)[z["lp"][[pos[str(i)] for i in tr.id]].argmax(1)]
    b = (tr.half == "B").to_numpy()
    print(f"{name:12s} all {BA(tr.model, pred):.4f}   half A {BA(tr.model[~b], pred[~b]):.4f}   half B {BA(tr.model[b], pred[b]):.4f}"
          f"   kimi recall B {np.mean(pred[b & (tr.model == 'kimi-k3').to_numpy()] == 'kimi-k3'):.3f}")
