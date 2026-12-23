# robust-764: wall-clock guard (keeps the last valid submission, never lets the notebook overrun or crash)
import os, sys, time, shutil, threading, traceback
import pandas as pd
GUARD_LIMIT_S = float(os.environ.get("NTL_GUARD_S", str(505 * 60)))   # 8 h 25 min after the notebook started (input mounting before the first cell also counts)
GUARD_T0 = globals().get("NOTEBOOK_STARTED", time.monotonic())
LAST_GOOD = "/kaggle/working/last-good.parquet" if os.path.isdir("/kaggle/working") else os.path.abspath("last-good.parquet")
GUARD_OUT = globals().get("OUT", "/kaggle/working/submission.parquet")
_GUARD = {"stop": False, "why": "", "saved": 0, "running": False}

def _guard_valid(path):
    try:
        f = globals()["validate_submission"](path) if "validate_submission" in globals() else pd.read_parquet(path)
        return f is not None and len(f) > 0
    except Exception:
        return False

def _guard_save(*_):
    if _GUARD["stop"] or not os.path.exists(GUARD_OUT) or not _guard_valid(GUARD_OUT):
        return
    if os.path.exists(LAST_GOOD) and os.path.getmtime(LAST_GOOD) >= os.path.getmtime(GUARD_OUT):
        return
    tmp = LAST_GOOD + ".tmp"
    shutil.copyfile(GUARD_OUT, tmp); os.replace(tmp, LAST_GOOD); _GUARD["saved"] += 1
    print(f"[guard] checkpoint {_GUARD['saved']} saved at {(time.monotonic() - GUARD_T0) / 60:.0f} min", flush=True)

def _guard_fallback():
    if os.path.exists(LAST_GOOD) and _guard_valid(LAST_GOOD):
        shutil.copyfile(LAST_GOOD, GUARD_OUT + ".tmp"); os.replace(GUARD_OUT + ".tmp", GUARD_OUT)
        print("[guard] submission = last checkpoint", flush=True); return
    if os.path.exists(GUARD_OUT) and _guard_valid(GUARD_OUT):
        print("[guard] submission = current file", flush=True); return
    try:  # nothing finished yet: a quick CPU classifier still gives a valid file
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
        tr = pd.read_csv(os.path.join(DATA, "train.csv")); te = pd.read_csv(os.path.join(DATA, "test.csv"), dtype={"id": str})
        tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=24000, sublinear_tf=True)
        clf = LinearSVC(C=1, random_state=113).fit(tf.fit_transform(tr.text.fillna("")), tr.model)
        pd.DataFrame({"id": te.id, "model": clf.predict(tf.transform(te.text.fillna("")))}).to_parquet(GUARD_OUT, index=False)
        print("[guard] submission = CPU fallback classifier", flush=True)
    except Exception as e:
        print("[guard] fallback failed:", repr(e), flush=True)

def _guard_descendants():
    """PIDs of every process started below this kernel (read from /proc, no extra package needed)."""
    parent = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except Exception:
                pass
    out, todo = [], [os.getpid()]
    while todo:
        p = todo.pop()
        kids = [c for c, pp in parent.items() if pp == p]
        out += kids; todo += kids
    return out

def _guard_kill_children(quiet=False):
    import signal
    try:
        kids = _guard_descendants()
        for p in kids:
            try: os.kill(p, signal.SIGTERM)
            except Exception: pass
        t = time.monotonic()
        while kids and time.monotonic() - t < 8 and any(os.path.exists(f"/proc/{p}") for p in kids):
            time.sleep(0.5)
        for p in _guard_descendants():
            try: os.kill(p, signal.SIGKILL)
            except Exception: pass
        if kids or not quiet:
            print(f"[guard] stopped {len(kids)} child processes", flush=True)
    except Exception as e:
        print("[guard] child stop failed:", repr(e), flush=True)

def _guard_stop(why):
    if _GUARD["stop"]:
        return
    _GUARD["stop"], _GUARD["why"] = True, why
    print(f"[guard] STOP at {(time.monotonic() - GUARD_T0) / 60:.0f} min: {why}; remaining cells are skipped", flush=True)
    _guard_fallback()

def _guard_cell_error(e):
    print("[guard] cell error:", "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:], flush=True)
    _guard_stop(f"{type(e).__name__}: {str(e)[:200]}")

import ast as _ast
class _GuardWrap(_ast.NodeTransformer):
    """Every later cell runs inside try/except, so an error ends the run cleanly with the last good file."""
    def visit_Module(self, node):
        if _GUARD["stop"]:
            node.body = [_ast.Pass()]
            return _ast.fix_missing_locations(node)
        if not node.body:
            return node
        handler = _ast.ExceptHandler(type=_ast.Name("BaseException", _ast.Load()), name="_guard_e",
            body=[_ast.Expr(_ast.Call(_ast.Name("_guard_cell_error", _ast.Load()), [_ast.Name("_guard_e", _ast.Load())], []))])
        node.body = [_ast.Try(body=node.body, handlers=[handler], orelse=[], finalbody=[])]
        return _ast.fix_missing_locations(node)

def _guard_watch():
    while not _GUARD["stop"]:
        left = GUARD_LIMIT_S - (time.monotonic() - GUARD_T0)
        if left <= 0:
            print(f"[guard] time limit reached at {GUARD_LIMIT_S / 60:.0f} min", flush=True)
            _GUARD["stop"] = True; _GUARD["why"] = "time limit"
            _guard_fallback()
            break
        time.sleep(min(30.0, max(0.5, left)))
    # after a stop: keep stopping every worker the running cell starts (the heavy stages all run in subprocesses);
    # the cell then fails or finishes, its error is caught, and the remaining cells are skipped
    while True:
        _guard_kill_children(quiet=True)
        time.sleep(2.0)

def _guard_pre(*_):
    _GUARD["running"] = True

def _guard_post(*_):
    _GUARD["running"] = False
    _guard_save()

_ip = get_ipython()
_ip.events.register("pre_run_cell", _guard_pre)
_ip.events.register("post_run_cell", _guard_post)
_ip.ast_transformers.append(_GuardWrap())
threading.Thread(target=_guard_watch, daemon=True).start()
print(f"[guard] on: limit {GUARD_LIMIT_S / 60:.0f} min after start, checkpoint {LAST_GOOD}", flush=True)
