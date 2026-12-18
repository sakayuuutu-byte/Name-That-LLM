"""Stage 0: which characters / shapes never (or almost never) appear in the host's passages, versus the pool?
Share of passages that contain each pattern at least once, host train vs Open Pool (all rows), overall and per lab.
    python stage0/exp33b_never_in_host.py POOL.parquet train.csv
"""
import sys, re
import numpy as np, pandas as pd

POOL, TRAIN = sys.argv[1:3]
train = pd.read_csv(TRAIN)
pool = pd.read_parquet(POOL, columns=["text", "model"])
pool = pool[pool.model.isin(train.model.unique()) & pool.text.notna()].sample(120000, random_state=0)
PAT = {
    "asterisk *": r"\*", "exclamation !": r"!", "slash /": r"/", "parenthesis (": r"\(", "ellipsis": r"…|\.\.\.",
    "en dash –": r"–", "em dash —": r"—", "newline": r"\n", "hash #": r"#", "colon :": r":", "semicolon ;": r";",
    "question ?": r"\?", "digit": r"\d", "ampersand &": r"&", "straight dq \"": r"\"", "curly dq “”": r"[“”]",
    "curly apos ’": r"’", "straight apos '": r"'", "percent %": r"%", "bracket [": r"\[", "underscore _": r"_",
    "not ending in . ! ?": r"[^.!?\"”’)]\s*$", "starts lowercase": r"^\s*[a-z]",
}
lab = lambda m: m.split("-")[0]
rows = []
for k, p in PAT.items():
    rx = re.compile(p)
    h = train.text.map(lambda t: bool(rx.search(t)))
    q = pool.text.map(lambda t: bool(rx.search(t)))
    r = dict(pattern=k, host=h.mean(), pool=q.mean())
    for L in ("claude", "gemini", "gpt", "glm", "kimi", "qwen3.8"):
        r[f"host_{L}"] = h[train.model.map(lab) == L].mean()
        r[f"pool_{L}"] = q[pool.model.map(lab) == L].mean()
    rows.append(r)
R = pd.DataFrame(rows).sort_values("host")
pd.set_option("display.width", 250)
print("share of passages containing the pattern (host train 2,699 vs 120k pool rows)")
print(R[["pattern", "host", "pool"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\nper lab (host / pool):")
for r in R.to_dict("records"):
    print(f"{r['pattern']:22s} " + "  ".join(f"{L[:6]} {r['host_' + L]:.3f}/{r['pool_' + L]:.3f}" for L in ("claude", "gemini", "gpt", "glm", "kimi", "qwen3.8")))
