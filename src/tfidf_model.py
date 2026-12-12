"""CPU TF-IDF + LogisticRegression model. Gives probabilities to ensemble with UltraBERT.

    python src/tfidf_model.py --train train.csv --test test.csv --out submission.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def fit_predict(train_text, train_y, test_text):
    v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True,
                         min_df=2, lowercase=False)
    v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False,
                         token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xa = hstack([v1.fit_transform(train_text), v2.fit_transform(train_text)]).tocsr()
    Xb = hstack([v1.transform(test_text), v2.transform(test_text)]).tocsr()
    m = LogisticRegression(C=10, max_iter=3000).fit(Xa, train_y)
    return m.predict_proba(Xb), m.classes_


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from ntl_post import assign_by_prompt
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    tr, te = pd.read_csv(a.train), pd.read_csv(a.test)
    probs, classes = fit_predict(tr.text, tr.model, te.text)
    np.save(a.out.replace(".csv", "_probs.npy"), probs)
    te["model"] = assign_by_prompt(te.text, probs, classes)
    te[["id", "model"]].to_csv(a.out, index=False)
    print(te[["id", "model"]].head())
