"""Build the training set for the Gemini-only reader (4 classes: gemini-3.1-pro-preview / 3.6 / 3.7 / 3.8-flash).

Source: the Open Pool (pool parquet with the reader's flag columns). Same filters as our readers, plus the Gemini 3.7
routing-risk flag. Per class up to PER rows, preferring rows whose prompt group was also answered by another Gemini
model (so topic does not give the class away), with at most CAP rows from any single source dataset.
The prompt groups are split 90/10: the 10% is a held-out check inside the pool (column `hold`).

    python reader/make_gemini_set.py POOL.parquet train.csv gemini_set [PER] [CAP]
"""
import sys, os
import numpy as np, pandas as pd

POOL, TRAIN, OUT = sys.argv[1:4]
PER = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
CAP = int(sys.argv[5]) if len(sys.argv) > 5 else 1200
G = ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
cols = ["id", "text", "model", "prompt_group", "source_dataset", "source_license", "max_cos_train", "max_sim_train_prompt",
        "flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk"]
p = pd.read_parquet(POOL, columns=cols)
train = pd.read_csv(TRAIN)
p = p[p.model.isin(G) & p.text.notna()]
for f in cols[-4:]:
    p = p[~p[f].fillna(False).astype(bool)]
p = p[(p.max_sim_train_prompt.fillna(0) < 0.20) & (p.max_cos_train.fillna(0) < 0.90) & ~p.text.isin(set(train.text))]
p = p.drop_duplicates("text")
p["shared"] = p.prompt_group.map(p.groupby("prompt_group").model.nunique())
rng = np.random.default_rng(0)
p["r"] = rng.random(len(p))
out = []
for m in G:
    q = p[p.model == m].sort_values(["shared", "r"], ascending=[False, True])
    q = q[q.shared >= 2].groupby("source_dataset").head(CAP)  # shared-prompt rows first, capped per source
    q = pd.concat([q, p[(p.model == m) & ~p.id.isin(q.id)].sort_values("r").groupby("source_dataset").head(CAP)])
    out.append(q.groupby("source_dataset").head(CAP).head(PER))
d = pd.concat(out)
pg = np.sort(d.prompt_group.astype(str).unique()); rng.shuffle(pg)
hold = set(pg[: len(pg) // 10])
d["hold"] = d.prompt_group.astype(str).isin(hold)
d = d[["id", "text", "model", "prompt_group", "source_dataset", "source_license", "hold"]].sample(frac=1, random_state=0)
os.makedirs(OUT, exist_ok=True)
d.to_parquet(os.path.join(OUT, "gemini_pool.parquet"), index=False, compression="zstd")
print(pd.crosstab(d.model, d.hold))
print(d.groupby("model").source_dataset.nunique().rename("sources"))
print("licences:", d.source_license.value_counts().to_dict())
