"""CPU embeddings of train.csv with a small frozen model (Kaggle-GPU-free component).
python cv/embed_cpu.py MODEL_DIR OUT.npz [N_ROWS] [MAX_LEN]
Saves last-token (EOS-appended) and mean-pooled states of several layers."""
import sys, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
md, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
ml = int(sys.argv[4]) if len(sys.argv) > 4 else 384
torch.set_num_threads(4)
tr = pd.read_csv("train.csv")
if n: tr = tr.iloc[:n]
tok = AutoTokenizer.from_pretrained(md)
m = AutoModel.from_pretrained(md, torch_dtype=torch.float32).eval()
L = m.config.num_hidden_layers
picks = sorted(set([L // 2, (3 * L) // 4, L]))
eos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
order = np.argsort([len(t) for t in tr.text])
res = {f"last{p}": [None] * len(tr) for p in picks} | {f"mean{p}": [None] * len(tr) for p in picks}
t0, bs = time.time(), 8
with torch.inference_mode():
    for s in range(0, len(tr), bs):
        idx = order[s:s + bs]
        ids = [tok(tr.text.iloc[i], add_special_tokens=False)["input_ids"][:ml] + [eos] for i in idx]
        T = max(map(len, ids))
        x = torch.full((len(ids), T), tok.pad_token_id or 0); a = torch.zeros_like(x)
        for r, q in enumerate(ids):  # left padding -> last token at position -1
            x[r, T - len(q):] = torch.tensor(q); a[r, T - len(q):] = 1
        hs = m(input_ids=x, attention_mask=a, output_hidden_states=True).hidden_states
        for p in picks:
            h = hs[p].float()
            last = h[:, -1]; mean = (h * a[..., None]).sum(1) / a.sum(1, keepdim=True)
            for r, i in enumerate(idx):
                res[f"last{p}"][i] = last[r].numpy().astype(np.float16)
                res[f"mean{p}"][i] = mean[r].numpy().astype(np.float16)
        if s // bs % 25 == 0:
            print(f"{s+len(idx)}/{len(tr)} {time.time()-t0:.0f}s", flush=True)
np.savez(out, ids=tr.id.values, **{k: np.stack(v) for k, v in res.items()})
print("done", time.time() - t0)
