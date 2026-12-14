"""exp17: is there a keyed, exact-context token bias (a SynthID-style watermark) in Gemini text, and do 3.7 and 3.8 share it?

SynthID-Text biases each next-token choice with a pseudo-random score from hash(key, previous tokens). Its footprint:
a model-specific preference for token t after an EXACT context c that is (a) reproducible across independent passages
of the same model, (b) not explained by the shorter context (one token less), because changing any context token
re-draws the random score. Natural style varies smoothly with context and is mostly explained by the shorter context.

Proxy tokens: lower-cased words and punctuation (most common English words are single Gemini/Gemma tokens).
For model M with prompt-disjoint halves A, B and two DISJOINT reference corpora R1, R2 (other labs; a shared reference
would correlate e_A and e_B by itself):
    e_X(c, t) = [p_X(t|c) - p_R(t|c)] - [p_X(t|c') - p_R(t|c')]      c = last K tokens, c' = last K-1 tokens
    consistency(M) = corr(e_A vs R1, e_B vs R2) over (c, t) with enough counts
Controls: non-Gemini labels. Cross-version: corr(e_M1 vs R1, e_M2 vs R2).

usage: python cv/exp17_synthid_probe.py POOL_PARQUET [K] [MIN_COUNT] [WORDS_PER_MODEL]
"""
import re, sys, gc
from collections import Counter, defaultdict
import numpy as np, pandas as pd

pool = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MINC = int(sys.argv[3]) if len(sys.argv) > 3 else 3
WORDS = int(sys.argv[4]) if len(sys.argv) > 4 else 900_000
REF_WORDS = 6_000_000
rng = np.random.default_rng(0)
TOK = re.compile(r"\w+|[^\w\s]")
GEM = ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
CTRL = ["claude-opus-5", "claude-sonnet-5", "gpt-5.6-sol", "gpt-5.6-terra", "glm-5.3", "kimi-k3"]

P = pd.read_parquet(pool, columns=["text", "model", "lab", "prompt_group", "source_dataset"])
P["pg"] = P.prompt_group.astype(str) + "|" + P.source_dataset
lab = dict(zip(P.model, P.lab))


def take(df, words, seed=0):
    df = df.sample(frac=1, random_state=seed)
    return df[df.text.str.count(" ").cumsum() <= words]


def toks(t):
    return ["<s>"] * K + TOK.findall(t.lower())


def count(texts, keepK=None, keepK1=None):
    cK, cK1 = defaultdict(Counter), defaultdict(Counter)
    for t in texts:
        w = toks(t)
        for i in range(K, len(w)):
            c = tuple(w[i - K:i])
            if keepK is None or c in keepK:
                cK[c][w[i]] += 1
            if keepK1 is None or c[1:] in keepK1:
                cK1[c[1:]][w[i]] += 1
    return cK, cK1


def frequent(cK):
    return {c for c, v in cK.items() if sum(v.values()) >= MINC and "<s>" not in c}


def dev(X, R, ctxs):
    (xK, xK1), (rK, rK1) = X, R
    out = {}
    for c in ctxs:
        nx, nr = sum(xK[c].values()), sum(rK[c].values())
        nx1, nr1 = sum(xK1[c[1:]].values()), sum(rK1[c[1:]].values())
        if min(nx, nr) < MINC or min(nx1, nr1) == 0:
            continue
        for t in set(xK[c]) | set(rK[c]):
            out[(c, t)] = (xK[c][t] / nx - rK[c][t] / nr) - (xK1[c[1:]][t] / nx1 - rK1[c[1:]][t] / nr1)
    return out


def corr(a, b):
    keys = list(set(a) & set(b))
    if len(keys) < 50:
        return np.nan, len(keys)
    x = np.array([a[k] for k in keys]); y = np.array([b[k] for k in keys])
    return float(np.corrcoef(x, y)[0, 1]), len(keys)


print(f"K={K} min count {MINC}; words per model {WORDS:,}; reference {REF_WORDS:,} words per half", flush=True)
res, e_all, ctx_all = {}, {}, {}
for m in GEM + CTRL:
    d = take(P[P.model == m], WORDS)
    pgs = d.pg.unique(); a = set(rng.choice(pgs, len(pgs) // 2, replace=False))
    A, B = d[d.pg.isin(a)].text.tolist(), d[~d.pg.isin(a)].text.tolist()
    ca, cb, call = count(A), count(B), count(A + B)
    ctxs = frequent(ca[0]) & frequent(cb[0])
    ctx_full = frequent(call[0])
    need = ctxs | ctx_full
    others = [o for o in P.model.unique() if lab[o] != lab[m]]
    ref = pd.concat([take(P[P.model == o], 2 * REF_WORDS // len(others), seed=1) for o in others]).text.sample(frac=1, random_state=2)
    r1 = count(ref.iloc[::2], need, {c[1:] for c in need}); r2 = count(ref.iloc[1::2], need, {c[1:] for c in need})
    r, n = corr(dev(ca, r1, ctxs), dev(cb, r2, ctxs))
    e_all[m] = (dev(call, r1, ctx_full), dev(call, r2, ctx_full))
    res[m] = r
    print(f"  {m:<24} {lab[m]:<10} half-vs-half {r:+.4f}  (pairs {n:6d}, se~{1/np.sqrt(max(n,1)):.3f})", flush=True)
    del ca, cb, call, r1, r2, ref; gc.collect()

g = [res[m] for m in GEM]; o = [res[m] for m in CTRL]
print(f"\nGemini mean {np.nanmean(g):+.4f}  vs controls mean {np.nanmean(o):+.4f} (sd {np.nanstd(o):.4f})")
print("\ncross-version agreement corr(e_M1 vs R1, e_M2 vs R2)")
pairs = [("gemini-3.7-flash", "gemini-3.8-flash"), ("gemini-3.6-flash", "gemini-3.8-flash"),
         ("gemini-3.6-flash", "gemini-3.7-flash"), ("gemini-3.1-pro-preview", "gemini-3.8-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("claude-opus-5", "claude-sonnet-5"),
         ("gemini-3.8-flash", "gpt-5.6-sol"), ("gemini-3.7-flash", "claude-opus-5")]
for a, b in pairs:
    r, n = corr(e_all[a][0], e_all[b][1])
    print(f"  {a:<24} ~ {b:<18} {r:+.4f}  (pairs {n}, se~{1/np.sqrt(max(n,1)):.3f})")
