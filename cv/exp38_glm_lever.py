"""exp38: tune the GLM likelihood stage (V1) offline on our fresh hold-out.

Inputs (from the notebook sakayuya/ntl-diag-glm-fresh-do-not-select and our 0.780 fresh diag):
  DIR/final-logits-base.npz   base logits of the 0.780 copy on the fresh rows
  DIR/fresh_labels.csv        true labels (id, model, set)
  DIR/ll_model.json           the V1 head (W, entropy_ref)
  DIR/glm_part*/v1_member.npz raw member scores (ll, ll_m3) for every fresh row read

The update is recomputed with the stage's own functions (taken from the notebook cell
v1_stage.py), so the original setting (coverage 0.40, alpha 0.55, W as shipped) is
reproduced and every other setting is scored the same way.

Usage: python cv/exp38_glm_lever.py DIR [--nb notebooks/glm-diag-fresh.ipynb]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax


def load_v1(nb):
    cells = json.loads(Path(nb).read_text())["cells"]
    s = next("".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in cells if c["cell_type"] == "code"
             and ("".join(c["source"]) if isinstance(c["source"], list) else c["source"]).startswith("%%writefile v1_stage.py"))
    ns = {"__name__": "v1_stage_offline"}
    exec(compile(s.split("\n", 1)[1], "v1_stage.py", "exec"), ns)
    return ns


def bal_acc(y, p, classes):
    accs = [np.mean(p[y == c] == c) for c in classes if np.any(y == c)]
    return float(np.mean(accs))


def apply(v1, zl, ll_full, have, labels, model, order, cover, alpha, wmul, ramp_on=True):
    n = len(zl)
    sel = np.asarray([j for j in order[: int(cover * n)] if have[j]], dtype=int)
    if len(sel) == 0:
        return zl
    ll = ll_full[sel]
    m3 = v1["marginal_logodds"](ll, labels)
    delta, info = v1["compute_hybrid_delta"](zl, ll, labels, model["W"] * wmul, model["entropy_ref"],
                                              hybrid_alpha=alpha, ll_m3_override=m3)
    if ramp_on:
        pos = np.empty(n, dtype=int)
        pos[order] = np.arange(n)
        ramp = np.clip((pos[sel] / n - 0.30) / 0.10, 0.0, 1.0)
        if np.any(ramp) and alpha > 0:
            delta = delta + 0.10 * ramp[:, None] * (info["w3"] * m3 - info["w18"] * ll)
    out = zl.copy()
    out[sel] = zl[sel] + delta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--nb", default="notebooks/glm-diag-fresh.ipynb")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    v1 = load_v1(a.nb)
    model = json.loads((d / "ll_model.json").read_text())
    with np.load(d / "final-logits-base.npz", allow_pickle=False) as f:
        ids = f["ids"].astype(str)
        labels = f["labels"].astype(str).tolist()
        z = f["logits"].astype(np.float64)
    lab = pd.read_csv(d / "fresh_labels.csv", dtype={"id": str}).set_index("id").loc[ids]
    y = np.asarray([labels.index(m) for m in lab.model])
    sets = lab["set"].to_numpy()
    zl = log_softmax(z, 1)
    idx = {k: i for i, k in enumerate(ids)}
    ll_full = np.zeros_like(zl)
    have = np.zeros(len(ids), dtype=bool)
    for p in sorted(glob.glob(str(d / "glm_part*/v1_member.npz"))):
        with np.load(p, allow_pickle=False) as m:
            assert m["labels"].astype(str).tolist() == labels
            r = [idx[k] for k in m["ids"].astype(str)]
            ll_full[r] = m["ll"]
            have[r] = True
    print(f"rows {len(ids)}, member scores for {have.sum()} ({have.mean():.1%})")
    g = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    mass = np.exp(zl[:, g]).sum(1)
    order = np.argsort(-mass, kind="stable")
    classes = np.unique(y)

    def score(out):
        p = out.argmax(1)
        return (bal_acc(y, p, classes),
                bal_acc(y[sets == "kirderf"], p[sets == "kirderf"], np.unique(y[sets == "kirderf"])),
                bal_acc(y[sets == "coltondowning"], p[sets == "coltondowning"], np.unique(y[sets == "coltondowning"])))

    # Where do the true GLM rows sit in the reading order, and what happens to GLM rows vs the other rows?
    isg = np.isin(y, g)
    pos = np.empty(len(ids), dtype=int); pos[order] = np.arange(len(ids))
    for c in [0.25, 0.40, 0.60]:
        print(f"cover {c:.2f}: true GLM rows inside the read part {np.sum(isg & (pos < c * len(ids)))}/{isg.sum()}")
    fab = labels.index("claude-fable-5")
    top2 = np.argsort(-zl, 1)[:, :2]
    pri = np.isin(top2, g + [fab]).any(1) & np.isin(top2, g).any(1) | np.isin(top2[:, :1], g).ravel()
    order_f = np.r_[order[pri[order]], order[~pri[order]]]

    def split(out):
        p = out.argmax(1)
        ng = ~isg
        return np.mean(p[isg] == y[isg]), bal_acc(y[ng], p[ng], np.unique(y[ng])), int(isg.sum())

    base = score(zl)
    ref_out = apply(v1, zl, ll_full, have, labels, model, order, 0.40, 0.55, 1.0)
    ref = score(ref_out)
    print(f"base           BA {base[0]:.4f} (kirderf {base[1]:.4f} / colton {base[2]:.4f})")
    print(f"shipped 0.40/0.55/W1  BA {ref[0]:.4f} (kirderf {ref[1]:.4f} / colton {ref[2]:.4f})  gain {ref[0]-base[0]:+.4f}")
    print("\nGLM rows (accuracy) vs other rows (BA over the other 16 classes)")
    for name, o in [("base", None), ("mass order", order), ("glm-or-fable top2 first", order_f)]:
        for cover in ([0.0] if o is None else [0.25, 0.40, 0.60, 1.0]):
            for alpha in ([0.55] if o is None else [0.55, 1.0]):
                out = zl if o is None else apply(v1, zl, ll_full, have, labels, model, o, cover, alpha, 1.0)
                ga, oa, ng = split(out); s_ = score(out)
                print(f"  {name:24s} cover {cover:.2f} alpha {alpha:.2f}: GLM rows {ga:.3f} (n {ng})  others {oa:.4f}  all BA {s_[0]:.4f}")
    rows = []
    for cover in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        for alpha in [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0]:
            for wmul in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
                out = apply(v1, zl, ll_full, have, labels, model, order, cover, alpha, wmul)
                s = score(out)
                rows.append(dict(cover=cover, alpha=alpha, wmul=wmul, ba=s[0], kirderf=s[1], colton=s[2],
                                 changed=int((out.argmax(1) != ref_out.argmax(1)).sum())))
    df = pd.DataFrame(rows).sort_values("ba", ascending=False)
    pd.set_option("display.width", 200)
    print("\nTop 15 settings (BA on all fresh rows; changed = rows that differ from the shipped setting)")
    print(df.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for key in ["cover", "alpha", "wmul"]:
        print(f"\nBest BA per {key}")
        print(df.groupby(key).ba.max().to_string(float_format=lambda v: f"{v:.4f}"))

    # Is the best setting better than the shipped one beyond noise? Class bootstrap of the paired difference.
    # The best is chosen from many settings, so this interval is optimistic; read it as an upper bound.
    best = df.iloc[0]
    best_out = apply(v1, zl, ll_full, have, labels, model, order, best.cover, best.alpha, best.wmul)
    pb, pr = best_out.argmax(1), ref_out.argmax(1)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(a.boot):
        cs = rng.choice(classes, len(classes))
        diffs.append(np.mean([np.mean(pb[y == c] == c) - np.mean(pr[y == c] == c) for c in cs]))
    lo, hi = np.percentile(diffs, [5, 95])
    print(f"\nbest {dict(cover=best.cover, alpha=best.alpha, wmul=best.wmul)} vs shipped: "
          f"{best.ba - ref[0]:+.4f}, class bootstrap 90% [{lo:+.4f}, {hi:+.4f}] (optimistic: best of {len(df)})")


if __name__ == "__main__":
    main()
