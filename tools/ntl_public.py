"""Watch the competition's public notebooks and prepare a robust copy of a new one.

    python tools/ntl_public.py watch [--top 40]          # snapshot of the top public notebooks + what changed since the last one
    python tools/ntl_public.py scan  owner/slug          # its inputs, lineage and the known LB-tuned settings, with values
    python tools/ntl_public.py robust owner/slug --out notebooks/<name>.ipynb   # copy with the robust settings applied

Then push the copy with its inputs (private, never submits):
    python notebooks/kaggle_push.py --base owner/slug --notebook notebooks/<name>.ipynb --slug sakayuya/<name> --title "..."

The Kaggle API token is injected by this environment's proxy for www.kaggle.com. The list API gives no scores: the order
of sortBy=scoreDescending is the public-board order, and the score shown is the one written in the title, if any.
"""
import argparse, datetime as dt, json, re, subprocess, sys
from pathlib import Path

API = "https://www.kaggle.com/api/v1"
ROOT = Path(__file__).resolve().parents[1]
WATCH = ROOT / "watch"

# Settings that public notebooks tune on the public board. robust: value we set (None = report only), why: our evidence.
KNOBS = [
    dict(name="sinkhorn", pat=r"([\"']--sinkhorn[\"'],\s*[\"'])([\d.]+)([\"'])", robust=None,
         why="soft 0.30: neutral at real test size, +-0.002 even with very unequal counts (exp32; exp12's -0.003..-0.008 came from 450-row samples); only the hard/full version is a proven risk (exp2)"),
    dict(name="n_exact (group joint)", pat=r"(_ga\.fit\([\s\S]{0,600}?n_exact=)(\d+)()", robust=None,
         why="no CV evidence either way (exp10 suggests exact posteriors on small groups are mildly positive); report only"),
    dict(name="hybrid-alpha", pat=r"([\"']--hybrid-alpha[\"'],\s*[\"'])([\d.]+)([\"'])", robust="0.35",
         why="CV exp7: 0.20-0.50 all equal; keep the original 0.35"),
    dict(name="tail ramp", pat=r"(delta \+= )([.\d]+)(\*ramp)", robust="0.0",
         why="CV exp7: no effect at cover 0.40"),
    dict(name="max-cover", pat=r"([\"']--max-cover[\"'],\s*[\"'])([\d.]+)([\"'])", robust=lambda v: "0.40" if float(v) > 0.45 else v,
         why="CV exp7: 0.30-0.40 best on 4 bases, >= 0.60 worse"),
    dict(name="V1_DEADLINE_H", pat=r"(V1_DEADLINE_H\s*=\s*)([\d.]+)()", robust=None, why="time budget, report only"),
    dict(name="CLM_W", pat=r"(CLM_W\s*=\s*)([\d.]+)()", robust=None, why="class-LM weight, no CV evidence yet"),
    dict(name="CLM_W (tuple)", pat=r"(CLM_ENABLED, CLM_W,[^=]*=\s*True,\s*)([\d.]+)()", robust=None, why="class-LM weight, no CV evidence yet"),
    dict(name="GLM_ALPHA", pat=r"(GLM_ALPHA\s*=\s*)([\d.]+)()", robust=None, why="no CV evidence yet"),
    dict(name="MIX_FROM", pat=r"(MIX_FROM\s*=\s*)(\d+)()", robust=None, why="exact vs approximate group matching size policy, report only"),
    dict(name="GLM_OFFSET", pat=r"(GLM_OFFSET\s*=\s*)([\d.]+)()", robust=None, why="no CV evidence yet"),
    dict(name="STYLE_SCALE", pat=r"(STYLE_SCALE\s*=\s*)([\d.]+)()", robust=None, why="no CV evidence yet"),
]
WARN = [(r"linear_sum_assignment|(?i:hungarian)", "hard one-to-one assignment: it scored 0.380 for us on the public board")]


def get(path):
    r = subprocess.run(["curl", "-sS", "-m", "180", f"{API}/{path}"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        sys.exit(f"bad response for {path}: {r.stdout[:200]} {r.stderr[:200]}")


def title_score(t):
    m = re.search(r"\b0[.\-_ ]?(7\d\d)\b", t)
    return float("0." + m.group(1)) if m else None


def listing(sort, n):
    out, page = [], 1
    while len(out) < n:
        ks = get(f"kernels/list?competition=name-that-llm&sortBy={sort}&pageSize=100&page={page}")
        if isinstance(ks, dict):  # API error, e.g. {"code": 429, "message": "TooManyRequests"}
            raise SystemExit(f"kernels/list failed: {ks}")
        if not ks:
            break
        out += ks; page += 1
    return [dict(ref=k["ref"], title=k["title"], votes=k["totalVotes"], last_run=k["lastRunTime"][:16],
                 title_score=title_score(k["title"])) for k in out[:n]]


def watch(a):
    WATCH.mkdir(exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    snap = dict(time=now.isoformat(timespec="minutes"), top=listing("scoreDescending", a.top), newest=listing("dateCreated", 40))
    prev_files = sorted(WATCH.glob("snapshot-*.json"))
    prev = json.loads(prev_files[-1].read_text()) if prev_files else None
    (WATCH / f"snapshot-{now:%Y%m%d-%H%M}.json").write_text(json.dumps(snap, indent=1, ensure_ascii=False))
    print(f"# Public notebooks, {snap['time']} (board order; score from the title)\n")
    old_rank = {k["ref"]: i for i, k in enumerate(prev["top"])} if prev else {}
    for i, k in enumerate(snap["top"][:a.show]):
        r = old_rank.get(k["ref"])
        move = "NEW" if prev and r is None else ("" if r is None or r == i else f"{r + 1}->{i + 1}")
        print(f"{i + 1:3d}. {str(k['title_score'] or ''):5s} {move:7s} {k['votes']:4d} votes  run {k['last_run']}  {k['ref']}  | {k['title'][:70]}")
    best = max([k["title_score"] or 0 for k in snap["top"]] + [0])
    print(f"\nbest score in a title: {best}")
    if prev:
        seen = {k["ref"] for k in prev["top"]} | {k["ref"] for k in prev["newest"]}
        new = [k for k in snap["top"] if k["ref"] not in seen]
        print(f"new in the top {a.top} since {prev['time']}: " + (", ".join(k["ref"] for k in new) or "none"))


def pull(ref):
    if ref.endswith(".ipynb"):                      # a local copy (e.g. uploaded by hand): no Kaggle metadata
        return {"currentVersionNumber": "local file"}, json.loads(Path(ref).read_text())
    u, s = ref.split("/")
    d = get(f"kernels/pull?userName={u}&kernelSlug={s}")
    return d["metadata"], json.loads(d["blob"]["source"])


def cells_src(nb):
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]


def scan(a):
    m, nb = pull(a.ref)
    src = cells_src(nb); allc = "\n".join(src)
    n = sum(len(m.get(k) or []) for k in ("datasetDataSources", "kernelDataSources", "modelDataSources", "competitionDataSources"))
    print(f"# {a.ref}  version {m.get('currentVersionNumber')}  {len(src)} cells  {n} inputs (Kaggle max 50)")
    links = sorted(set(re.findall(r"kaggle\.com/code/([\w\-]+/[\w\-]+)", "\n".join(s for c, s in zip(nb["cells"], src) if c["cell_type"] == "markdown"))))
    print("lineage (notebooks it links to):", ", ".join(links) or "none")
    print("\n| setting | values found | robust value | why |\n|---|---|---|---|")
    for k in KNOBS:
        vals = [mm.group(2) for mm in re.finditer(k["pat"], allc)]
        if vals:
            rb = k["robust"](vals[0]) if callable(k["robust"]) else k["robust"]
            print(f"| {k['name']} | {', '.join(vals)} | {rb if rb is not None else '(report only)'} | {k['why']} |")
    for pat, msg in WARN:
        if re.search(pat, allc):
            print(f"\nWARNING: {msg}")
    return m, nb


def robust(a):
    m, nb = scan(a)
    allc = "\n".join(cells_src(nb))
    changes = []
    if "mix_from" in allc:
        print("\nnote: n_exact kept (exact-matching family: the group solver was tested on held-out prompts, not on the board)")
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for k in KNOBS:
            if k["robust"] is None:
                continue
            if k["name"].startswith("n_exact") and "mix_from" in allc:
                continue    # kirilltym's exact-matching family: n_exact 5 is part of its held-out-tested group solver
            def rep(mm, k=k):
                new = k["robust"](mm.group(2)) if callable(k["robust"]) else k["robust"]
                if new != mm.group(2):
                    changes.append(f"{k['name']}: {mm.group(2)} -> {new}")
                return mm.group(1) + new + mm.group(3)
            s = re.sub(k["pat"], rep, s)
        c["source"] = s.splitlines(True)
    note = (f"> **Robust copy of [{a.ref}](https://www.kaggle.com/code/{a.ref})** (version {m.get('currentVersionNumber')}), made with "
            f"`tools/ntl_public.py robust`. Public-board-tuned settings set back to values our cross-validation supports:\n>\n"
            + "".join(f"> - {x}\n" for x in changes) + ">\n> Everything else is unchanged.\n")
    nb["cells"].insert(0, dict(cell_type="markdown", metadata={}, source=note.splitlines(True)))
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"\nwrote {a.out}: {len(changes)} change(s)" + "".join(f"\n  - {x}" for x in changes))
    if not changes:
        print("  (nothing to change: the copy equals the original apart from the note)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("watch"); w.add_argument("--top", type=int, default=40); w.add_argument("--show", type=int, default=25)
    s = sp.add_parser("scan"); s.add_argument("ref")
    r = sp.add_parser("robust"); r.add_argument("ref"); r.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(watch=watch, scan=scan, robust=robust)[a.cmd](a)


if __name__ == "__main__":
    main()
