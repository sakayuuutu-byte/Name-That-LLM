"""Build a matched training set for a pair reader (default: gemini-3.7-flash vs gemini-3.8-flash).

Source: the Open Pool parquet. Only prompt groups answered by BOTH models are used, one passage of each per group,
so the topic never tells the two apart. Filters: the readers' usual ones (no near-train prompts, no train-prompt
regenerations, no Kaggle Benchmarks proxy rows, no 3.7 routing-risk rows), plus any route that names a Kaggle proxy.
Prompt groups are split 90/10 (column `hold`) for a held-out check.

    python reader/make_pair_set.py POOL.parquet train.csv OUT.parquet [MAX_GROUPS] [LABEL_A] [LABEL_B]
"""
import sys
import numpy as np, pandas as pd

POOL, TRAIN, OUT = sys.argv[1:4]
MAXG = int(sys.argv[4]) if len(sys.argv) > 4 else 5000
A = sys.argv[5] if len(sys.argv) > 5 else "gemini-3.7-flash"
B = sys.argv[6] if len(sys.argv) > 6 else "gemini-3.8-flash"
cols = ["id", "text", "model", "prompt_group", "source_dataset", "source_license", "gen_route", "max_cos_train",
        "max_sim_train_prompt", "flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling",
        "flag_gemini37_routing_risk"]
p = pd.read_parquet(POOL, columns=cols)
train = pd.read_csv(TRAIN)
p = p[p.model.isin([A, B]) & p.text.notna() & p.prompt_group.notna()]
for f in cols[-4:]:
    p = p[~p[f].fillna(False).astype(bool)]
route = p.gen_route.fillna("").str.lower()
p = p[~route.str.contains("kaggle") & ~route.str.contains("proxy")]
p = p[(p.max_sim_train_prompt.fillna(0) < 0.20) & (p.max_cos_train.fillna(0) < 0.90) & ~p.text.isin(set(train.text))]
p = p[p.text.str.split().str.len().between(30, 320)].drop_duplicates("text")
both = p.groupby("prompt_group").model.nunique()
p = p[p.prompt_group.map(both) == 2]
rng = np.random.default_rng(0)
p = p.assign(r=rng.random(len(p))).sort_values("r")
d = p.groupby(["prompt_group", "model"]).head(1)                       # one passage of each model per group
groups = np.sort(d.prompt_group.astype(str).unique()); rng.shuffle(groups)
groups = set(groups[:MAXG])
d = d[d.prompt_group.astype(str).isin(groups)]
gl = sorted(groups); hold = set(gl[i] for i in rng.permutation(len(gl))[: len(gl) // 10])
d = d.assign(hold=d.prompt_group.astype(str).isin(hold))
d = d[["id", "text", "model", "prompt_group", "source_dataset", "source_license", "gen_route", "hold"]].sample(frac=1, random_state=0)
d.to_parquet(OUT, index=False)
print(pd.crosstab(d.model, d.hold))
print("routes:", d.groupby("model").gen_route.value_counts().to_dict())
print("sources per model:", d.groupby("model").source_dataset.nunique().to_dict())
