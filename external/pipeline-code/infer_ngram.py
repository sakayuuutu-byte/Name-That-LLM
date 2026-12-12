#!/usr/bin/env python3
# CPU member: TF-IDF char 1-5 + word 1-2, SGD log-loss, fit on an Open Pool sample plus train.csv (train rows
# weighted), writes test log-probabilities to /kaggle/working/lp_ngram.npy.
#   python infer_ngram.py <pool_n> <train_w>
import glob, re, sys, time
import numpy as np, pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
L2I = {l: i for i, l in enumerate(LABELS)}
t0 = time.time()
norm = lambda s: re.sub('\\s+', ' ', str(s)).strip().lower()
pool_n, train_w = (int(sys.argv[1]), float(sys.argv[2]))
_cd = [d for d in {__import__('os').path.dirname(p) for p in __import__('glob').glob('/kaggle/input/**/test.csv', recursive=True)} if __import__('os').path.exists(d + '/train.csv')]
COMP = sorted(_cd, key=lambda d: ('name-that-llm' not in d, len(d)))[0] if _cd else '/kaggle/input/competitions/name-that-llm'
tr = pd.read_csv(COMP + '/train.csv')
te = pd.read_csv(COMP + '/test.csv')
op = pd.read_parquet(glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)[0])
op = op[op.model.isin(LABELS)].copy()
op['nt'] = op.text.map(norm)
op = op[~op.nt.isin(set(tr.text.map(norm)) | set(te.text.map(norm)))].drop_duplicates('nt')
per = pool_n // 18
parts = []
for l, g in op.groupby('model'):
    w = g.match_weight.fillna(0).clip(lower=1e-06).values
    k = min(per, len(g))
    parts.append(g.iloc[np.random.default_rng(0).choice(len(g), size=k, replace=False, p=w / w.sum())])
pool = pd.concat(parts)
v1 = TfidfVectorizer(analyzer='char', ngram_range=(1, 5), min_df=3, sublinear_tf=True, lowercase=False, max_features=800000, dtype=np.float32)
v2 = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=True, token_pattern='(?u)\\b\\w+\\b|[^\\w\\s]', max_features=400000, dtype=np.float32)
txt = pool.text.tolist() + tr.text.tolist()
v1.fit(txt)
v2.fit(txt)
X = lambda t: hstack([v1.transform(t), v2.transform(t)]).tocsr()
Xa = X(txt)
ya = np.concatenate([pool.model.map(L2I).values, tr.model.map(L2I).values])
w = np.concatenate([np.ones(len(pool)), np.full(len(tr), train_w)])
cw = {k: len(ya) / (18 * max(1, (ya == k).sum())) for k in range(18)}
w = w * np.array([cw[k] for k in ya])
clf = SGDClassifier(loss='log_loss', alpha=2e-06, max_iter=30, tol=None, random_state=0, n_jobs=4).fit(Xa, ya, sample_weight=w)
lp = clf.predict_log_proba(X(te.text.tolist())).astype(np.float32)
np.save('/kaggle/working/lp_ngram.npy', lp)
print('ngram member done', lp.shape, 'in %.1f min' % ((time.time() - t0) / 60), flush=True)
