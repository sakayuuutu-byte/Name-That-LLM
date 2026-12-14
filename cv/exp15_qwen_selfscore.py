"""exp15 (H3): does an open Qwen model find qwen3.8-max's passages unusually likely, the way GLM-5.3 does for GLM texts?

Scores every train passage with a small Qwen3 base model (CPU) and stores per-passage token log-prob statistics.
Then compares authors: rank of qwen3.8-max, and AUC of each statistic for qwen3.8-max vs every other author.

usage: python cv/exp15_qwen_selfscore.py MODEL_DIR TRAIN_CSV OUT_NPZ        (scoring, slow)
       python cv/exp15_qwen_selfscore.py --report TRAIN_CSV OUT_NPZ        (analysis)
"""
import sys, time
import numpy as np, pandas as pd

if sys.argv[1] != "--report":
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    mdir, train_csv, out = sys.argv[1:4]
    T = pd.read_csv(train_csv)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.bfloat16).eval()
    ids = [tok(t, add_special_tokens=False).input_ids[:320] for t in T.text]
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    order = np.argsort([len(x) for x in ids])
    stats = np.full((len(T), 6), np.nan, np.float32)
    t0 = time.time(); B = 8
    for bi in range(0, len(order), B):
        rows = order[bi:bi + B]
        seqs = [[bos] + ids[r] for r in rows]
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), tok.pad_token_id or 0); att = torch.zeros_like(x)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
        with torch.no_grad():
            lg = model(input_ids=x, attention_mask=att).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]
        ent = -(torch.softmax(lg[:, :-1], -1) * torch.log_softmax(lg[:, :-1], -1)).sum(-1)
        for i, s in enumerate(seqs):
            n = len(s) - 1
            v = lp[i, :n].numpy(); e = ent[i, :n].numpy()
            stats[rows[i]] = [v.mean(), np.median(v), np.percentile(v, 10), (v - (-e)).mean(), e.mean(), n]
        if bi % (B * 25) == 0:
            print(f"{bi + len(rows)}/{len(T)} rows, {time.time() - t0:.0f}s", flush=True)
    np.savez(out, stats=stats, ids=T.id.values)
    print("done", time.time() - t0)
else:
    from sklearn.metrics import roc_auc_score
    train_csv, out = sys.argv[2:4]
    T = pd.read_csv(train_csv); S = np.load(out, allow_pickle=True)["stats"]
    names = ["lp_mean", "lp_median", "lp_p10", "lp_minus_negent", "entropy", "n_tok"]
    D = pd.DataFrame(S, columns=names); D["model"] = T.model.values
    print("mean by author (sorted by lp_mean):")
    print(D.groupby("model")[names[:5]].mean().sort_values("lp_mean", ascending=False).round(3).to_string())
    q = D.model == "qwen3.8-max"
    print("\nAUC qwen3.8-max vs each other author (>0.5 = qwen scores higher); per statistic")
    rows = []
    for m in sorted(D.model.unique()):
        if m == "qwen3.8-max":
            continue
        o = D.model == m
        y = np.r_[np.ones(q.sum()), np.zeros(o.sum())]
        rows.append([m] + [roc_auc_score(y, np.r_[D.loc[q, c], D.loc[o, c]]) for c in names[:5]])
    print(pd.DataFrame(rows, columns=["vs"] + names[:5]).round(3).to_string(index=False))
    y = q.values.astype(int)
    print("\nqwen3.8-max vs all others:", {c: round(roc_auc_score(y, D[c]), 3) for c in names[:5]})
