# Name-That-LLM
Name That LLM

## Approach notes

- Data: 18 models x 150 prompts. Every prompt was answered once by each model.
- `src/tfidf_model.py`: char + word TF-IDF + LR (GroupKFold-by-prompt CV acc 34.3%).
- `src/ntl_post.py`: clusters test texts into prompt groups (ARI 0.93 on train) and
  solves a one-to-one Hungarian assignment per group -> CV acc 43.8% (+9.5pt).
  Ensemble its output with UltraBERT probabilities via `ensemble()`, then `assign_by_prompt()`.
