"""Interpretable style features for host-likeness checks (stage 0 of plan B).

Topic-free on purpose: punctuation and typography rates, sentence and word shape, pronoun use, formatting.
Char/word n-grams are left out because pool prompts differ from host prompts, so n-grams would separate
host from pool by topic alone.
"""
import re
import numpy as np
import pandas as pd

WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
SENT = re.compile(r"[.!?]+(?:\s|$)")
FEATS = {
    "em_dash": r"—", "spaced_em_dash": r" — ", "en_dash": r"–", "double_hyphen": r"--", "hyphen_word": r"\w-\w",
    "semicolon": r";", "colon": r":", "paren": r"\(", "comma": r",", "oxford_comma": r", (?:and|or) ",
    "curly_apos": r"’", "curly_dq": r"[“”]", "straight_apos": r"\w'\w", "straight_dq": r"\"",
    "exclam": r"!", "question": r"\?", "ellipsis": r"…|\.\.\.", "digit": r"\d", "asterisk": r"\*",
    "contraction": r"\b\w+(?:'|’)(?:s|t|re|ve|ll|d|m)\b", "we_our": r"\b(?:we|our|us|ours)\b",
    "you_your": r"\b(?:you|your|yours)\b", "i_me": r"\b(?:I|me|my)\b", "not_x_but": r"\bnot\b[^.;]{0,40}\bbut\b",
    "newline": r"\n", "slash": r"/", "ampersand": r"&",
}
RX = {k: re.compile(v, re.I if k in ("we_our", "you_your", "not_x_but", "contraction") else 0) for k, v in FEATS.items()}


def features(texts):
    rows = []
    for t in texts:
        t = t if isinstance(t, str) else ""
        w = WORD.findall(t)
        nw = max(1, len(w))
        r = {k: 100.0 * len(rx.findall(t)) / nw for k, rx in RX.items()}
        sents = [s for s in SENT.split(t) if s.strip()]
        sl = [len(WORD.findall(s)) for s in sents] or [nw]
        r.update(n_words=np.log(nw), sent_len=np.mean(sl), sent_len_sd=np.std(sl), word_len=np.mean([len(x) for x in w]) if w else 0,
                 ttr=len({x.lower() for x in w}) / nw, starts_quote=float(t[:1] in "\"“'‘"), ends_period=float(t.rstrip()[-1:] == "."))
        rows.append(r)
    return pd.DataFrame(rows)
