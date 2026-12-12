# Name-That-LLM
Name That LLM

## Approach notes

- Metric: balanced accuracy. Hidden test ~4000 rows, uneven model mix, few passages per prompt.
- Baseline: UltraBERT-380M 5-fold (public notebook), ~0.60 LB.
- NEGATIVE: hard Hungarian "one model per prompt" assignment scored 0.380 (forum reports the same).
  Train's 18-per-prompt structure does not carry over to the test.
- `notebooks/cell3_ensemble_assign.py`: safe post-processing, one switch per submission:
  1. `SINKHORN_ITERS = 2` (partial class balancing)
  2. `CENTER_W = 0.25` (light centring inside strict content clusters)
  3. `W_TFIDF = 0.1` (weak TF-IDF blend)
