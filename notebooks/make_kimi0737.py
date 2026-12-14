"""Build the robust-0737 + Kimi-K3 variant (and its diagnostic copy) from notebooks/robust-0737.ipynb.

Why: kimi-k3 is one of the weakest classes (local recall 0.54) and Kimi-K3 has open weights; the 0.734 rehearsal of the
d9i Kimi fusion (train, 2,699 rows) read 816 rows in 61 min and raised kimi-k3 recall 0.593 -> 0.740, BA +0.0115
(optimistic: the fusion was fitted on those rows; expect about half). 0.737 has no free time for it, so:

  1. GSQ 27B reader off (--gsq_share 0.0325 -> 0). It runs inside the base stage and blocks it for up to 90 min;
     its share of the blend is 3.25 %. Its run time becomes the Kimi window.
  2. V1 deadline = min(8.55 h, V1 start + 1.55 h). When the base ends at 7.0 h this is exactly robust-0737's 8.55 h,
     so V1 never gets less time than before; when the base ends earlier (no GSQ), V1 stops earlier and the rest is Kimi's.
  3. Kimi-K3 INT3 likelihood fusion as the very last stage (after the GPT class-LM stage), same code as the 0.734
     variant: rows whose top 3 holds kimi-k3, GLM-5.3 int4 as reference, only moves into / out of kimi-k3, fail-safe.
     Runs only if 50 min are left before 8.75 h (GLM reference ~13 min + one Kimi pass ~25-30 min + setup).

New input: model andy2709/kimi-k3-int3-t4 (8 instances). The GLM int4 store and the pipeline code are already inputs.

    python notebooks/make_kimi0737.py
"""
import json, re, sys
from pathlib import Path

_mk = (Path(__file__).resolve().parent / "make_kimi.py").read_text()
_ns = {"__file__": str(Path(__file__).resolve().parent / "make_kimi.py")}
exec(_mk[:_mk.index("nb = json.loads(SRC")], _ns)  # constants only, without building the 0.734 notebook
KIMI_CODE, KIMI_MD = _ns["KIMI_CODE"], _ns["KIMI_MD"]

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "robust-0737.ipynb"
DST = ROOT / "notebooks" / "robust-kimi-0737.ipynb"
DST_DIAG = ROOT / "notebooks" / "robust-kimi-0737-diag.ipynb"
KIMI_MODELS = [f"andy2709/kimi-k3-int3-t4/pyTorch/int3-t4-p{i}/{2 if i == 7 else 1}" for i in range(8)]

EDITS = [  # (cell, old, new): each old text must occur exactly once in that cell
    (34, '"--gsq_share",\n        "0.0325",', '"--gsq_share",\n        "0.0",  # robust-kimi: GSQ 27B off, its time goes to Kimi'),
    (36, "V1_DEADLINE_H = (\n        8.55  # all V1 work ends this many hours after the notebook started (the limit is 9 h)\n    )",
     "V1_WINDOW_H = 1.55  # robust-0737: base ends at 7.0 h at the latest, V1 deadline 8.55 h\n"
     "    V1_DEADLINE_H = min(8.55, (time.time() - NB_T0) / 3600 + V1_WINDOW_H)  # time saved earlier is left for Kimi\n"
     "    print(f\"V1 starts at {(time.time() - NB_T0) / 3600:.2f} h, deadline {V1_DEADLINE_H:.2f} h\", flush=True)"),
]

CODE = KIMI_CODE
for old, new in [
    ("KIMI_MIN_S = 25 * 60         # skip when less time than this is left",
     "KIMI_MIN_S = 50 * 60         # skip when less time than this is left (GLM reference + one Kimi pass + setup)"),
    ("# ---- Kimi-K3 INT3 likelihood fusion (robust + Kimi variant): last stage, fail-safe ----",
     "# ---- Kimi-K3 INT3 likelihood fusion (robust-0737 + Kimi variant): last stage, after the GPT class-LM, fail-safe ----"),
]:
    assert CODE.count(old) == 1, old
    CODE = CODE.replace(old, new)

# diagnostic bands: also report how much time was left when the stage was skipped
DIAG_OLD = CODE[CODE.index("def _kimi_diag(rep):"):CODE.index("if KIMI_ENABLED and FAST_COMMIT:")]
DIAG_NEW = '''def _kimi_diag(rep):
    """DIAGNOSTIC SUBMISSION ONLY: keep a stable share f of the rows, set the rest to 'gpt-5.5'.
    f: applied 1.0 | no_fusion 0.85 | skipped_time 0.30 + 0.40 * min(left / 50 min, 1) | anything else 0.15.
    Public score ~ 0.056 + f * (s - 0.056), s ~ 0.73: applied ~0.73, no_fusion ~0.63, skipped 0.26-0.53, error ~0.16."""
    st = rep.get('status')
    if st == 'applied':
        f = 1.0
    elif st == 'no_fusion':
        f = 0.85
    elif st == 'skipped_time':
        f = 0.30 + 0.40 * min(max(rep.get('left_s', 0), 0) / KIMI_MIN_S, 1.0)
    else:
        f = 0.15
    sub = pd.read_parquet(OUT)
    h = np.array([int(hashlib.md5(str(i).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for i in sub.id])
    sub.loc[h >= f, 'model'] = 'gpt-5.5'
    sub.to_parquet(OUT, index=False)
    print('Kimi DIAG: kept share', round(f, 4), flush=True)


'''
CODE = CODE.replace(DIAG_OLD, DIAG_NEW)
CODE = CODE.replace(
    "    print('Kimi stage:', json.dumps(_kimi_rep, default=str), flush=True)",
    "    _kimi_rep['started_h'] = round((_kimi_t0 - NB_T0) / 3600, 3)\n"
    "    print('Kimi stage:', json.dumps(_kimi_rep, default=str), flush=True)")

MD = KIMI_MD.replace("(added in the robust + Kimi variant)", "(added in the robust-0737 + Kimi variant)").replace(
    "- Skips itself when under 25 minutes are left,", "- Runs after the GPT class-LM stage. Skips itself when under 50 minutes are left before 8.75 h,")

NOTE = """
> - **Kimi-K3 stage (robust-kimi-0737)**: GSQ 27B reader off (share 3.25 %, up to 90 min of the base stage); V1 deadline
>   = min(8.55 h, V1 start + 1.55 h), so V1 keeps robust-0737's window; a last Kimi-K3 INT3 likelihood stage
>   (siddhantrajhans' d9i fusion, GLM-5.3 int4 reference) that only moves rows into / out of kimi-k3 and runs only with
>   50 minutes left. New input: model andy2709/kimi-k3-int3-t4 (8 instances).
"""


def build(diag):
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]
    for i, old, new in EDITS:
        src = "".join(cells[i]["source"])
        if src.count(old) != 1:
            sys.exit(f"cell {i}: expected 1 match of {old!r}, found {src.count(old)}")
        cells[i]["source"] = src.replace(old, new).splitlines(keepends=True)
    assert "_clm_member(OUT, V1_TEST_CSV" in "".join(cells[63]["source"])
    assert "validate_submission(OUT)" in "".join(cells[65]["source"])
    code = re.sub(r"(?m)^KIMI_DIAG = False ", "KIMI_DIAG = True  ", CODE) if diag else CODE
    assert re.findall(r"(?m)^KIMI_DIAG = (True|False) ", code) == [str(diag)]
    cells[64:64] = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
                    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": code.splitlines(keepends=True)}]
    head = "".join(cells[0]["source"]) + NOTE
    if diag:
        head = ("> ⚠️ **DIAGNOSTIC COPY — DO NOT SELECT AS A FINAL SUBMISSION.** `KIMI_DIAG = True` deliberately lowers the "
                "score to report whether the Kimi stage ran.\n\n") + head
    cells[0]["source"] = head.splitlines(keepends=True)
    return nb


for diag, dst in ((False, DST), (True, DST_DIAG)):
    dst.write_text(json.dumps(build(diag), ensure_ascii=False, indent=1))
    print("wrote", dst.relative_to(ROOT))
