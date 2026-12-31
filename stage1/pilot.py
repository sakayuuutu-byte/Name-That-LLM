"""Plan B, stage 1 pilot: which PROMPT BANK makes API passages look like the host's?

Stage 0 found that no public recipe reproduces the host, and that the gap is the same in all labs
(more we/our/you, longer sentences, fewer digits/parentheses). A competitor measured the same thing
directly: "The request template barely matters; the prompt bank does." So this pilot compares banks:

  R  reconstructed train prompts (pjmathematician/ntl-train-prompts-reconstructed, CC BY-SA 4.0).
     The host's own style lines ("vivid", "for a general audience", ...) are kept. Upper reference.
  N  NEW prompts on NEW topics, written by an LLM in the style of R (few-shot). The stage-2 candidate:
     usable for training without touching train prompts.
  G  control: the same new topics as N, asked plainly ("Explain {topic}.").

Every request: no system prompt, default sampling,
    {prompt}\n\nWrite a single paragraph of about {N} words, with no title or headings.
N log-uniform 40-250 (the host_exact form), first-party provider pinned through OpenRouter.

Steps (each refuses to spend more than --cap_usd in total, counted from OpenRouter's reported cost):
    python stage1/pilot.py models                       # resolve slugs + prices, no spend
    python stage1/pilot.py prompts  --cap_usd 0.5       # write stage1/out/bank_N.csv (and G) with one model
    python stage1/pilot.py generate --cap_usd 5 [--dry_run]
    python stage1/pilot.py check                        # hostlike_check per bank -> stage1/out/check.txt
The key is read from OPENROUTER_API_KEY if set; in the cloud session the proxy adds it instead.
"""
import argparse, json, math, os, random, re, subprocess, sys, time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
API = "https://openrouter.ai/api/v1"
SUFFIX = "\n\nWrite a single paragraph of about {n} words, with no title or headings."

# train label -> (search terms for the OpenRouter slug, first-party provider name, extra request fields)
TARGETS = {
    "gpt-5.6-sol":      (["openai/", "5.6", "sol"],   "OpenAI", {}),
    "gpt-5.6-luna":     (["openai/", "5.6", "luna"],  "OpenAI", {}),
    "gpt-5.6-terra":    (["openai/", "5.6", "terra"], "OpenAI", {}),
    "gemini-3.6-flash": (["google/", "3.6", "flash"], "Google AI Studio", {}),
    "gemini-3.7-flash": (["google/", "3.7", "flash"], "Google AI Studio", {}),
    "gemini-3.8-flash": (["google/", "3.8", "flash"], "Google AI Studio", {}),
    "glm-5.3":          (["z-ai/", "5.3"],            "Z.AI", {}),
    "glm-5.3-flash":    (["z-ai/", "5.3", "flash"],   "Z.AI", {}),
    "kimi-k3":          (["moonshotai/", "k3"],       "Moonshot AI", {"reasoning": {"effort": "high"}}),
    "qwen3.8-max":      (["qwen/qwen3.8-max"],        "Alibaba", {}),
}
PILOT_MODELS = ["gpt-5.6-luna", "gemini-3.6-flash", "glm-5.3-flash"]
PROMPT_WRITER = "gemini-3.6-flash"   # writes bank N; cheap, and any lab will do for prompt text


def hdr():
    h = {"Content-Type": "application/json"}
    if os.environ.get("OPENROUTER_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
    return h


def catalog():
    r = requests.get(API + "/models", timeout=60); r.raise_for_status()
    return r.json()["data"]


def resolve(cat, label):
    terms, _, _ = TARGETS[label]
    hits = [m for m in cat if all(t in m["id"].lower() for t in terms)]
    if label == "qwen3.8-max":                  # the plain model, not -prime / -0902
        hits = [m for m in hits if m["id"] == "qwen/qwen3.8-max"] or [{"id": "qwen/qwen3.8-max"}]  # live endpoint, unlisted
    if label == "kimi-k3":
        hits = [m for m in hits if m["id"] == "moonshotai/kimi-k3"]
    if label == "glm-5.3":                      # do not pick the flash model for the big one
        hits = [m for m in hits if "flash" not in m["id"].lower()]
    hits = [m for m in hits if ":free" not in m["id"]]
    return sorted(hits, key=lambda m: len(m["id"]))


class Spend:
    def __init__(self, cap):
        self.cap, self.path = cap, os.path.join(OUT, "spend.json")
        self.total = json.load(open(self.path))["usd"] if os.path.exists(self.path) else 0.0

    import threading as _t
    _lock = _t.Lock()

    def add(self, usd):
        with self._lock:
            self.total += usd
            json.dump({"usd": round(self.total, 6)}, open(self.path, "w"))

    def ok(self):
        return self.total < self.cap


def call(slug, provider, extra, text, spend, max_tokens=4000):
    body = {"model": slug, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "provider": {"order": [provider], "allow_fallbacks": False}, "usage": {"include": True}, **extra}
    for k in range(4):
        try:
            r = requests.post(API + "/chat/completions", headers=hdr(), json=body, timeout=300)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            time.sleep(5 * 2 ** k); continue
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * 2 ** k); continue
        r.raise_for_status(); j = r.json(); break
    else:
        raise RuntimeError("request failed after 4 tries")
    cost = float((j.get("usage") or {}).get("cost") or 0.0); spend.add(cost)
    msg = j["choices"][0]["message"]
    return (msg.get("content") or "").strip(), j.get("model", ""), j.get("provider", ""), cost, j["choices"][0].get("finish_reason")


def cmd_models(a):
    cat = catalog()
    for lab in TARGETS:
        hits = resolve(cat, lab)
        if not hits:
            print(f"{lab:18s} NOT FOUND"); continue
        m = hits[0]; p = m.get("pricing", {})
        print(f"{lab:18s} -> {m['id']:40s} in ${float(p.get('prompt', 0))*1e6:.2f}/M out ${float(p.get('completion', 0))*1e6:.2f}/M"
              + (f"   (also: {', '.join(h['id'] for h in hits[1:4])})" if len(hits) > 1 else ""))


def cmd_prompts(a):
    rec = pd.read_csv(os.path.join(HERE, "data", "train_prompts_reconstructed.csv"))
    rng = random.Random(0); spend = Spend(a.cap_usd)
    lab = PROMPT_WRITER; slug = resolve(catalog(), lab)[0]["id"]; prov = TARGETS[lab][1]
    banned = "; ".join(rec.topic.astype(str))
    rows = []
    while len(rows) < a.n_prompts and spend.ok():
        shots = rec.sample(15, random_state=rng.randint(0, 10**6))
        ask = ("Below are writing prompts from one prompt bank.\n\n"
               + "\n".join(f"- {p}" for p in shots.inferred_prompt) +
               f"\n\nWrite 10 NEW prompts for the same bank: same voice, same mix of domains and task types "
               f"(mostly 'explain a concept' and 'describe/narrate'; some argue or story), same kind of style "
               f"instructions. Each must be on a specific topic that is NOT any of these: {banned}.\n"
               'Return only JSON: [{"prompt": "...", "topic": "a short noun phrase naming the topic"}, ...]')
        txt, served, prov_used, cost, _ = call(slug, prov, {}, ask, spend, max_tokens=6000)
        m = re.search(r"\[.*\]", txt, re.S)
        try:
            got = json.loads(m.group(0)) if m else []
        except json.JSONDecodeError:
            got = []
        seen = {r["topic"].lower() for r in rows}
        rows += [g for g in got if isinstance(g, dict) and g.get("prompt") and g.get("topic")
                 and g["topic"].lower() not in seen]
        print(f"bank N: {len(rows)} prompts, spent ${spend.total:.4f}")
    rows = rows[:a.n_prompts]
    n = pd.DataFrame({"bank_id": [f"N{i:03d}" for i in range(len(rows))],
                      "prompt": [r["prompt"] for r in rows], "topic": [r["topic"] for r in rows]})
    n.to_csv(os.path.join(OUT, "bank_N.csv"), index=False)
    g = n.assign(bank_id=n.bank_id.str.replace("N", "G"), prompt="Explain " + n.topic.str.strip().str.rstrip(".") + ".")
    g.to_csv(os.path.join(OUT, "bank_G.csv"), index=False)
    print(f"wrote {len(n)} N and G prompts; total spent ${spend.total:.4f}")


def banks(n_prompts):
    rec = pd.read_csv(os.path.join(HERE, "data", "train_prompts_reconstructed.csv"))
    r = rec.sample(n_prompts, random_state=0)
    out = {"R": pd.DataFrame({"bank_id": "R" + r.prompt_id.astype(str), "prompt": r.inferred_prompt.values})}
    for b in "NG":
        p = os.path.join(OUT, f"bank_{b}.csv")
        if os.path.exists(p):
            out[b] = pd.read_csv(p).head(n_prompts)
    return out


def cmd_generate(a):
    spend = Spend(a.cap_usd); bk = banks(a.n_prompts)
    if not set("NG") <= set(bk):
        sys.exit("run `prompts` first (bank N and G missing)")
    cat = None if a.dry_run else catalog()
    path = os.path.join(OUT, "passages.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["key"])
    have = set(done.key); rows = []
    rng = random.Random(1)
    plan = []
    for lab in a.models:
        for b, df in bk.items():
            for r in df.itertuples():
                n = int(round(math.exp(rng.uniform(math.log(40), math.log(250)))))
                plan.append((lab, b, r.bank_id, r.prompt, n))
    todo = [p for p in plan if f"{p[0]}|{p[2]}" not in have]
    print(f"{len(plan)} requests planned, {len(todo)} to do; spent so far ${spend.total:.4f}, cap ${a.cap_usd}")
    if a.dry_run:
        for p in todo[:3]:
            print("---", p[0], p[2]); print(p[3] + SUFFIX.format(n=p[4]))
        return
    slugs = {lab: resolve(cat, lab)[0]["id"] for lab in a.models}
    for i, (lab, b, pid, prompt, n) in enumerate(todo):
        if not spend.ok():
            print(f"CAP REACHED at ${spend.total:.4f}; stopping (rerun with a higher --cap_usd to resume)"); break
        _, prov, extra = TARGETS[lab]
        try:
            txt, served, prov_used, cost, fin = call(slugs[lab], prov, extra, prompt + SUFFIX.format(n=n), spend)
        except requests.HTTPError as e:
            print(f"  {lab} {pid}: HTTP {e.response.status_code} {e.response.text[:200]}"); continue
        rows.append(dict(key=f"{lab}|{pid}", model=lab, bank=b, prompt_id=pid, n_target=n, text=txt,
                         served_model=served, provider=prov_used, cost=cost, finish=fin))
        if len(rows) % 20 == 0 or i == len(todo) - 1:
            pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)
            print(f"  {i+1}/{len(todo)}  spent ${spend.total:.4f}")
    pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)


def cmd_bulk(a):
    """Bank R only (all reconstructed host prompts), a.reps passages per prompt and model -> out/bulk.csv."""
    spend = Spend(a.cap_usd)
    rec = pd.read_csv(os.path.join(HERE, "data", "train_prompts_reconstructed.csv"))
    path = os.path.join(OUT, "bulk.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["key"])
    have = set(done.key); rows = []; rng = random.Random(2)
    plan = [(lab, f"R{r.prompt_id}", r.inferred_prompt, k, int(round(math.exp(rng.uniform(math.log(40), math.log(250))))))
            for lab in a.models for r in rec.itertuples() for k in range(a.reps)]
    if a.limit:
        plan = plan[:a.limit] if len(a.models) == 1 else [p for lab in a.models for p in [q for q in plan if q[0] == lab][:a.limit]]
    todo = [p for p in plan if f"{p[0]}|{p[1]}|{p[3]}" not in have]
    print(f"{len(plan)} planned, {len(todo)} to do; spent so far ${spend.total:.4f}, cap ${a.cap_usd}")
    slugs = {lab: resolve(catalog(), lab)[0]["id"] for lab in a.models}; print(slugs)
    for i, (lab, pid, prompt, k, n) in enumerate(todo):
        if not spend.ok():
            print(f"CAP REACHED at ${spend.total:.4f}; stopping"); break
        _, prov, extra = TARGETS[lab]
        try:
            txt, served, prov_used, cost, fin = call(slugs[lab], prov, extra, prompt + SUFFIX.format(n=n), spend)
        except Exception as e:
            print(f"  {lab} {pid}: {type(e).__name__} {str(e)[:200]}"); continue
        rows.append(dict(key=f"{lab}|{pid}|{k}", model=lab, bank="R", prompt_id=pid, rep=k, n_target=n, text=txt,
                         served_model=served, provider=prov_used, cost=cost, finish=fin))
        if len(rows) % 10 == 0 or i == len(todo) - 1:
            pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)
            print(f"  {i+1}/{len(todo)}  spent ${spend.total:.4f}  last ${cost:.4f}")
    pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)


VARIANTS = {  # stage-0 recipe search (12/31): request fields per variant
    "default": {},
    "low": {"reasoning": {"effort": "low"}},
    "off": {"reasoning": {"enabled": False}},
}


def cmd_recipe(a):
    """Same host prompts (bank R) for every model x variant -> out/recipe.csv; key model|variant|pid."""
    spend = Spend(a.cap_usd)
    rec = pd.read_csv(os.path.join(HERE, "data", "train_prompts_reconstructed.csv")).sample(a.n_prompts, random_state=7)
    path = os.path.join(OUT, "recipe.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["key"])
    have = set(done.key); rows = []
    nwords = {r.prompt_id: int(round(math.exp(random.Random(int(str(r.prompt_id).lstrip("p")))
                                               .uniform(math.log(40), math.log(250))))) for r in rec.itertuples()}
    plan = [(lab, v, f"R{r.prompt_id}", r.inferred_prompt, nwords[r.prompt_id]) for lab in a.models for v in a.variants
            for r in rec.itertuples()]
    todo = [p for p in plan if f"{p[0]}|{p[1]}|{p[2]}" not in have]
    print(f"{len(plan)} planned, {len(todo)} to do; spent so far ${spend.total:.4f}, cap ${a.cap_usd}")
    slugs = {lab: resolve(catalog(), lab)[0]["id"] for lab in a.models}; print(slugs)
    for i, (lab, v, pid, prompt, n) in enumerate(todo):
        if not spend.ok():
            print(f"CAP REACHED at ${spend.total:.4f}; stopping"); break
        _, prov, extra = TARGETS[lab]
        try:
            txt, served, prov_used, cost, fin = call(slugs[lab], prov, {**extra, **VARIANTS[v]}, prompt + SUFFIX.format(n=n),
                                                     spend, max_tokens=8000)
        except Exception as e:
            msg = getattr(getattr(e, "response", None), "text", str(e))
            print(f"  {lab} {v} {pid}: {type(e).__name__} {str(msg)[:200]}"); continue
        rows.append(dict(key=f"{lab}|{v}|{pid}", model=lab, variant=v, prompt_id=pid, n_target=n, text=txt,
                         served_model=served, provider=prov_used, cost=cost, finish=fin))
        if len(rows) % 10 == 0 or i == len(todo) - 1:
            pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)
            print(f"  {i+1}/{len(todo)}  spent ${spend.total:.4f}  last {lab}/{v} ${cost:.4f} {fin}")
    pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)


def cmd_gbulk(a):
    """Stage 1 (12/31): all 150 host prompts x a.reps, one variant per model (MODEL:VARIANT), threaded -> out/gbulk.csv."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    spend = Spend(a.cap_usd); lock = threading.Lock()
    rec = pd.read_csv(os.path.join(HERE, "data", "train_prompts_reconstructed.csv"))
    path = os.path.join(OUT, "gbulk.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["key"])
    have = set(done.key); rows = []
    mv = [x.split(":") for x in a.models]
    plan = []
    for lab, v in mv:
        for r in rec.itertuples():
            for k in range(a.reps):
                rng = random.Random(f"{r.prompt_id}|{k}")
                plan.append((lab, v, f"R{r.prompt_id}", r.inferred_prompt, k, int(round(math.exp(rng.uniform(math.log(40), math.log(250)))))))
    todo = [p for p in plan if f"{p[0]}|{p[1]}|{p[2]}|{p[4]}" not in have]
    print(f"{len(plan)} planned, {len(todo)} to do; spent so far ${spend.total:.4f}, cap ${a.cap_usd}", flush=True)
    slugs = {lab: resolve(catalog(), lab)[0]["id"] for lab, _ in mv}

    def one(p):
        lab, v, pid, prompt, k, n = p
        with lock:
            if not spend.ok():
                return
        _, prov, extra = TARGETS[lab]
        try:
            txt, served, prov_used, cost, fin = call(slugs[lab], prov, {**extra, **VARIANTS[v]}, prompt + SUFFIX.format(n=n),
                                                     spend, max_tokens=8000)
        except Exception as e:
            print(f"  {lab} {pid} {k}: {type(e).__name__} {str(e)[:150]}", flush=True); return
        with lock:
            rows.append(dict(key=f"{lab}|{v}|{pid}|{k}", model=lab, variant=v, prompt_id=pid, rep=k, n_target=n, text=txt,
                             served_model=served, provider=prov_used, cost=cost, finish=fin))
            if len(rows) % 25 == 0:
                pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)
                print(f"  {len(rows)}/{len(todo)}  spent ${spend.total:.4f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    pd.concat([done, pd.DataFrame(rows)]).to_csv(path, index=False)
    print(f"done {len(rows)} new rows, spent ${spend.total:.4f}", flush=True)


def cmd_check(a):
    p = pd.read_csv(os.path.join(OUT, "passages.csv"))
    p = p[p.text.astype(str).str.split().str.len() >= 20]
    lines = []
    for b in sorted(p.bank.unique()):
        f = os.path.join(OUT, f"check_{b}.csv"); p[p.bank == b][["model", "text"]].to_csv(f, index=False)
        res = subprocess.run([sys.executable, os.path.join(HERE, "..", "stage0", "hostlike_check.py"), f, a.train],
                             capture_output=True, text=True)
        lines += [f"== bank {b} ==", res.stdout.strip() or res.stderr.strip()[-500:]]
    txt = "\n".join(lines); print(txt)
    open(os.path.join(OUT, "check.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["models", "prompts", "generate", "check", "bulk", "recipe", "gbulk"])
    ap.add_argument("--cap_usd", type=float, default=5.0)
    ap.add_argument("--n_prompts", type=int, default=60)
    ap.add_argument("--models", nargs="+", default=PILOT_MODELS)
    ap.add_argument("--train", default=os.path.join(HERE, "..", "train.csv"))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--variants", nargs="+", default=["default"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="bulk: at most this many requests per model (probe)")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    {"models": cmd_models, "prompts": cmd_prompts, "generate": cmd_generate, "check": cmd_check, "bulk": cmd_bulk, "recipe": cmd_recipe, "gbulk": cmd_gbulk}[a.step](a)
