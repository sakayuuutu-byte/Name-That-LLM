"""Training data for our second writer (plan B, docs/PLAN_B_WRITER_JA.md).

One row per target passage: its label and up to four other answers to the same prompt (mates, cut to 600 characters).
Sources: the official train.csv (all 2,699 rows, put first) and crtproduction's Open Pool, with these rows removed:
  - Kaggle Benchmarks proxy rows (flag_kb_proxy, flag_kb_proxy_after_ruling): never used for training;
  - kimi-k3 rows not generated with reasoning "high" (the test's Kimi setting, RESULTS H6);
  - rows on a prompt of our fresh hold-out (kirderf prompt_canon) and rows whose text is in the hold-out.
Classes are interleaved so that any prefix of the file is balanced; Gemini and GPT classes get 1.5x the quota
(79 % of the writer's remaining errors are inside those families, cv/exp57b).

    python writer2/build_data.py --train train.csv --pool POOL.parquet --fresh_prompts ntl_kgen_all.csv \
        --fresh_text fresh_data__test.csv --out writer2_data.parquet
"""
import argparse
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--fresh_prompts", required=True)
ap.add_argument("--fresh_text", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--quota", type=int, default=4000)
ap.add_argument("--hard", type=float, default=1.5)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
key = lambda s: re.sub(r"\s+", " ", str(s)).strip()[:200]

train = pd.read_csv(a.train)
LABELS = sorted(train.model.unique())
assert len(LABELS) == 18
pool = pd.read_parquet(a.pool, columns=["id", "text", "model", "prompt_group", "prompt_canon", "flag_kb_proxy",
                                        "flag_kb_proxy_after_ruling", "gen_reasoning"])
n0 = len(pool)
keep = pool.model.isin(LABELS) & pool.text.notna() & (pool.text.str.len() > 40)
keep &= ~pool.flag_kb_proxy.fillna(False).astype(bool) & ~pool.flag_kb_proxy_after_ruling.fillna(False).astype(bool)
keep &= ~((pool.model == "kimi-k3") & (pool.gen_reasoning != "high"))
fp = set(pd.read_csv(a.fresh_prompts, usecols=["prompt_canon"]).prompt_canon.dropna())
keep &= ~pool.prompt_canon.isin(fp)
ft = set(pd.read_csv(a.fresh_text).text.map(key))
keep &= ~pool.text.map(key).isin(ft)
keep &= ~pool.text.map(key).isin(set(train.text.map(key)))
pool = pool[keep].drop_duplicates("text").reset_index(drop=True)
print(f"pool {n0} -> {len(pool)} after filters")

# mates: up to four other answers to the same prompt, drawn at random (pool rows: from the filtered pool, train rows: train)
def mates_of(df, gcol, rows):
    groups = df.groupby(gcol).indices
    g = df[gcol].values
    out = []
    for i in rows:
        ix = groups[g[i]]
        ix = ix[ix != i]
        pick = rng.choice(ix, size=min(4, len(ix)), replace=False) if len(ix) else []
        out.append([df.text.values[j][:600] for j in pick])
    return out


train = train.reset_index(drop=True)
train["mates"] = mates_of(train, "prompt_id", range(len(train)))
fam = lambda l: l.split("-")[0]
parts = {}
for l in LABELS:
    q = int(a.quota * (a.hard if fam(l) in ("gemini", "gpt") else 1.0))
    s = pool[pool.model == l]
    s = s.iloc[rng.permutation(len(s))[:q]]
    s = s.assign(mates=mates_of(pool, "prompt_group", s.index))
    parts[l] = s
    print(f"{l:24s} {len(s):5d} of {int((pool.model == l).sum()):6d} (quota {q})")
# interleave by rank / class size, so any prefix keeps the class proportions (hard families 1.5x)
order = []
for l, s in parts.items():
    for r, i in enumerate(s.index):
        order.append(((r + rng.random()) / len(s), l, i))
order.sort()
body = pd.DataFrame([{"text": pool.text[i], "label": l, "mates": parts[l].mates[i], "src": "pool"} for _, l, i in order])
head = train.sample(frac=1, random_state=a.seed)[["text", "model", "mates"]].rename(columns={"model": "label"}).assign(src="train")
# train rows spread over the first part of the stream (2 per 20 pool rows) rather than all at the start
out = []
h = head.to_dict("records")
for k, r in enumerate(body.to_dict("records")):
    if k % 10 == 0 and h:
        out.append(h.pop())
    out.append(r)
out += h
out = pd.DataFrame(out)
out["y"] = out.label.map({l: i for i, l in enumerate(LABELS)})
out["n_mates"] = out.mates.map(len)
print(len(out), "rows;", (out.src == "train").sum(), "from train; mates per row:", out.n_mates.value_counts().sort_index().to_dict())
out.to_parquet(a.out, index=False)
