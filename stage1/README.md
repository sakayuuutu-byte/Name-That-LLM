# Plan B, stage 1 pilot: prompt banks

`pilot.py` tests which prompt bank makes API passages look like the host's (see the docstring).
Stage 0 found the host gap is shared by all labs. A competitor reported "the request template barely matters; the prompt bank does".
So the variable here is the bank, not the instruction wording.

| bank | prompts | role |
|---|---|---|
| R | reconstructed train prompts (`data/train_prompts_reconstructed.csv`, pjmathematician, CC BY-SA 4.0), host style lines kept | upper reference |
| N | new topics, written by an LLM in R's style | stage-2 candidate |
| G | N's topics asked plainly ("Explain X.") | control |

Recipe: no system prompt, default sampling, host_exact suffix, N log-uniform 40–250, first-party provider pinned.
Models: gpt-5.6-luna, gemini-3.6-flash, glm-5.3-flash. Plan: 60 prompts × 3 banks × 3 models = 540 calls, hard cap `--cap_usd`.

## Judge resolution (measured, `hostlike_check.py` style AUC)
- Null (host vs host, n=40): AUC 0.501, sd 0.074.
- Public Open Pool samples, same three models: 0.72–0.75 (GLM 0.68), sd 0.03–0.09 at n=40, 0.03–0.05 at n=80.
- One bank × one model at n=60 is about ±0.06. The decision uses the mean over the three models.

## Update after exp34 (free)
- The R arm is already answered by an existing set (cv/RESULTS.md exp34): reconstructed prompts bring Kimi to 0.59, Qwen to 0.62 and Gemini-3.8 to 0.69, from 0.72–0.78. Run N vs G only (`--skip_R` is not implemented; drop R by editing `banks()` if wanted).
- Gemini passages need an em-dash filter: host Gemini has almost none.

## Decision rule (fixed before running)
- **Go to stage 2** only if bank N's mean AUC is ≤ 0.64, i.e. about 0.08 below the pool's 0.72, and N is within 0.04 of R.
- If R itself is not below about 0.66, the prompts do not explain the gap. Stop plan B; the remaining gap is a host-side filter or settings.
- Anything in between is unknown (未検証), not a result.
