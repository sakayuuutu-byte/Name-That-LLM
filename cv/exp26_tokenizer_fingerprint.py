"""exp26 (idea 3): tokenizer fingerprint. Hypothesis: a model's text is unusually compact under its own tokenizer.
Checked with the Qwen3 tokenizer (qwen3.8-max should then rank most compact among the 18 answers to a prompt), and
the token statistics are added to the local stacker to see whether they carry anything the readers do not.
    python cv/exp26_tokenizer_fingerprint.py QWEN3_TOKENIZER_DIR
"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, 'cv')
from oofkit import *
from transformers import AutoTokenizer
tr, labels, y, lps, pb = load()
tok = AutoTokenizer.from_pretrained(sys.argv[1])
ntok = np.array([len(i) for i in tok(list(tr.text), add_special_tokens=False)["input_ids"]], float)
nchar = tr.text.str.len().to_numpy(float); nword = tr.text.str.split().str.len().to_numpy(float)
A = np.c_[np.ones(len(tr)), nchar, nword]; resid = (ntok - A @ np.linalg.lstsq(A, ntok, rcond=None)[0]) / ntok
tr = tr.assign(resid=resid); rank = tr.groupby("prompt_id").resid.rank(pct=True)
print("within-prompt compactness rank under the Qwen3 tokenizer (0 = most compact), by label:")
print(rank.groupby(tr.model).mean().sort_values().round(3).to_string())
T = np.c_[nchar / ntok, ntok / nword, resid, np.log(ntok)]
cols = [c for c in pb['chatc'].columns if c.split(':')[1] in ('lp_mean','lp_q10','lp_q25','lp_q50','ent_mean','logrank_mean','top1','bpc')]
base = np.hstack([lps[f'{m}__stage1_on_train'] for m in MEMBERS] + [pb['chatc'][cols].values.astype(float)])
for seed in range(3):
    F = folds(tr, seed)
    b0 = BA(y, stack_oof(base, y, F).argmax(1)); b1 = BA(y, stack_oof(np.hstack([base, T]), y, F).argmax(1))
    tonly = BA(y, stack_oof(T, y, F).argmax(1))
    print(f"seed {seed}: stack {b0:.4f}  + token stats {b1:.4f} ({b1 - b0:+.4f})   token stats alone {tonly:.4f}")
