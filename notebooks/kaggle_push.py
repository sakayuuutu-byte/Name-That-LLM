"""Create / update a private Kaggle notebook with all its inputs attached in one call (Kaggle API kernels/push).

The inputs are copied from a base notebook (its live metadata), minus `remove`, plus `add`. Kaggle caps a notebook
at 50 inputs. Pushing starts a saved-version run right away; it never submits to the competition.

    python notebooks/kaggle_push.py --base sakayuya/0-734-glm-ramp-class-tagged-gpt-sibl-c8b037 \
        --notebook notebooks/robust-kimi-0734.ipynb --slug sakayuya/ntl-robust-kimi-0734 --title "NTL robust + Kimi 0734" \
        --variant kimi [--dry-run]

Auth: the API token is injected by this environment's network proxy for www.kaggle.com (no local key needed).
"""
import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
API = "https://www.kaggle.com/api/v1"


def call(method, path, body=None):
    cmd = ["curl", "-sS", "-m", "300", "-X", method, f"{API}/{path}"]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
    r = subprocess.run(cmd, input=json.dumps(body) if body is not None else None, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        sys.exit(f"bad response: {r.stdout[:300]} {r.stderr[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="owner/slug of the notebook whose inputs are copied")
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--variant", choices=["none", "kimi", "kimi0737"], default="none")
    ap.add_argument("--swap", action="append", default=[], metavar="OLD=NEW",
                    help="replace a dataset input of the base by another (repeatable)")
    ap.add_argument("--add-dataset", action="append", default=[], metavar="OWNER/SLUG",
                    help="attach one more dataset input (repeatable), e.g. our plan-B reader")
    ap.add_argument("--add-model", action="append", default=[], metavar="OWNER/MODEL/FRAMEWORK/VARIATION/VERSION",
                    help="attach one more model input (repeatable), e.g. qwen-lm/qwen-3/transformers/1.7b-base/1")
    ap.add_argument("--add-kernel", action="append", default=[], metavar="OWNER/SLUG",
                    help="attach the output of one more notebook (repeatable), e.g. our fresh diag")
    ap.add_argument("--base-json", help="saved kernels/pull response of --base (use when kernels/pull is rate-limited)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    owner, slug = a.base.split("/")
    if a.base_json:
        m = json.loads(Path(a.base_json).read_text())["metadata"]
    else:
        r = call("GET", f"kernels/pull?userName={owner}&kernelSlug={slug}")
        if "metadata" not in r:
            sys.exit(f"kernels/pull failed: {r}")
        m = r["metadata"]
    ds, kn, md = list(m.get("datasetDataSources") or []), list(m.get("kernelDataSources") or []), list(m.get("modelDataSources") or [])
    ds = [s for s in ds if s]  # an input that was deleted or made private comes back as "" and fails the push
    if a.variant == "kimi":
        from make_kimi import UNUSED_INPUTS, KIMI_INPUTS
        gone = set(UNUSED_INPUTS)
        missing = gone - set(ds) - set(kn)
        assert not missing, f"not inputs of the base: {missing}"
        ds = [s for s in ds if s not in gone] + [s for s in KIMI_INPUTS["datasets"] if s not in ds]
        kn = [s for s in kn if s not in gone]
        md = md + [s for s in KIMI_INPUTS["models"] if s not in md]
    if a.variant == "kimi0737":  # robust-0737 already has the GLM int4 store and the pipeline code: add the Kimi weights
        from make_kimi0737 import KIMI_MODELS
        md = md + [s for s in KIMI_MODELS if s not in md]
    for sw in a.swap:
        old, new = sw.split("=")
        assert old in ds, f"not a dataset input of the base: {old}"
        ds = [new if s == old else s for s in ds]
        print(f"swap {old} -> {new}")
        nbj = json.loads(Path(a.notebook).read_text())
        stale = [i for i, c in enumerate(nbj["cells"]) if c["cell_type"] == "code" and f'"{old}"' in "".join(c["source"])]
        assert not stale, f"code cells {stale} still name {old}: the scoring run's input check would fail; rename it there too"
    ds = ds + [s for s in a.add_dataset if s not in ds]
    kn = kn + [s for s in a.add_kernel if s not in kn]
    md = md + [s for s in a.add_model if s.lower() not in {x.lower() for x in md}]
    if a.dry_run:
        print("models:", md)
    comp = m.get("competitionDataSources") or ["name-that-llm"]
    n = len(ds) + len(kn) + len(md) + len(comp)
    print(f"inputs: {len(ds)} datasets, {len(kn)} notebook outputs, {len(md)} models, {len(comp)} competition = {n}")
    assert n <= 50, "Kaggle allows at most 50 inputs"
    body = dict(slug=a.slug, newTitle=a.title, text=Path(a.notebook).read_text(), language="python", kernelType="notebook",
                isPrivate=True, enableGpu=True, enableTpu=False, enableInternet=False,
                machineShape=m.get("machineShape") or "NvidiaTeslaT4", datasetDataSources=ds, competitionDataSources=comp,
                kernelDataSources=kn, modelDataSources=md, categoryIds=[])
    if a.dry_run:
        print("dry run: nothing pushed")
        return
    r = call("POST", "kernels/push", body)
    print(json.dumps(r, indent=1)[:1500])


if __name__ == "__main__":
    main()
