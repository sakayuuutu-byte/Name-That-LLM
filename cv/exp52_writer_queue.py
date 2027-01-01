"""exp52: which rows give the writer's gain on the fresh passages, and what reading order gets most of it early.
Compares the 0.796 queue (least certain first) with the 0.797 queue (Gemini Flash / Luna-Terra close calls interleaved)
and a per-row expected-gain order, as a function of how many rows the writer has time to read.

    python cv/exp52_writer_queue.py META.npz OUT_DIR
"""
import glob, sys
import numpy as np
sys.argv += []
exec(open("cv/exp51_writer_fresh.py").read().split("pub = decide")[0])  # loads data, decide(), ba(), boot()
pub = decide(0.6, 0.5, 1.0, 1.0, 0.97, 6)
z = L.copy(); m = np.flatnonzero(z.argmax(1) != y_cur); z[m, y_cur[m]] = z[m].max(1) + 1.0; z = lsm(z)
top2 = np.argsort(-z, 1)[:, :2]; srt = np.sort(z, 1); margin = srt[:, -1] - srt[:, -2]
gem = {tags.index(t) for t in ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}
lt = {tags.index(t) for t in ["gpt-5.6-luna", "gpt-5.6-terra"]}
close = np.array([(set(p) <= gem or set(p) <= lt) and mg < 1.5 for p, mg in zip(top2, margin)])
ch = pub != y_cur
good, bad = ch & (pub == yt), ch & (y_cur == yt)
print(f"close-call rows {close.sum()}: changed {(ch & close).sum()}, fixed {(good & close).sum()}, broke {(bad & close).sum()}")
print(f"other rows {(~close).sum()}: changed {(ch & ~close).sum()}, fixed {(good & ~close).sum()}, broke {(bad & ~close).sum()}")
o796 = np.argsort(margin, kind="stable")
a, b = [i for i in o796 if close[i]], [i for i in o796 if not close[i]]
o797 = [x for pair in zip(a, b) for x in pair] + a[len(b):] + b[len(a):]
print("\nrows read | 0.796 queue | 0.797 queue   (BA when only the first K rows of the queue get the writer)")
for K in [100, 200, 300, 500, 800, 1200, 1753]:
    r = []
    for o in (o796, o797):
        p = y_cur.copy(); ix = np.array(o[:K]); p[ix] = pub[ix]; r.append(ba(p))
    print(f"{K:9d} | {r[0]:.4f} | {r[1]:.4f}")
