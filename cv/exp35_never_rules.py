"""exp35: "this author never writes X" rules, mined inside prompt-grouped folds and applied to the tbn stack OOF.
A pattern is a rule for class c when it appears in 0 of c's training-fold passages but in >= MIN_OTHER of other
passages. On the held-out fold, a row whose text has the pattern loses class c (probability set to 0), and the
row's answer is re-taken. Reports BA change and how many answers changed (right->wrong, wrong->right)."""
import re, sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA
d = np.load(sys.argv[1], allow_pickle=True)
lab = list(d["labels"].astype(str)); y = d["y"]; folds = d["folds"]; lp = d["lp"]
t = pd.read_csv("train.csv").set_index("id").loc[d["ids"].astype(str)].text.values
PATS = {"em_dash": "\u2014", "spaced_em": " \u2014 ", "en_dash": "\u2013", "curly_apos": "\u2019", "straight_apos": "'",
        "curly_dq": "\u201c", "straight_dq": '"', "semicolon": ";", "colon": ":", "paren": "(", "exclam": "!",
        "question": "?", "ellipsis": "\u2026", "three_dots": "...", "digit": r"\d", "asterisk": "*", "slash": "/",
        "ampersand": "&", "hyphen_word": r"\w-\w", "double_hyphen": "--", "percent": "%", "bracket": "[",
        "oxford": r", and ", "we": r"\b[Ww]e\b", "you": r"\b[Yy]ou\b", "i_me": r"\b(I|me|my)\b", "contraction": r"\w'\w|\w\u2019\w"}
H = np.array([[bool(re.search(p if k in ("digit", "hyphen_word", "oxford", "we", "you", "i_me", "contraction") else re.escape(p), s))
               for k, p in PATS.items()] for s in t])
for MIN_OTHER in (0.03, 0.05, 0.10):
    q = np.exp(lp - lp.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); q0 = q.copy()
    rules = set()
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        for ci in range(len(lab)):
            inc = H[tr & (y == ci)].mean(0); oth = H[tr & (y != ci)].mean(0)
            for j in np.flatnonzero((inc == 0) & (oth >= MIN_OTHER)):
                rows = np.flatnonzero(te & H[:, j]); q[rows, ci] = 0; rules.add((lab[ci], list(PATS)[j]))
    p0, p1 = q0.argmax(1), q.argmax(1)
    print(f"MIN_OTHER {MIN_OTHER}: BA {BA(y, p0):.4f} -> {BA(y, p1):.4f}  changed {int((p0 != p1).sum())} "
          f"(wrong->right {int(((p0 != y) & (p1 == y)).sum())}, right->wrong {int(((p0 == y) & (p1 != y)).sum())})")
    print("   rules (all folds):", sorted(rules))
