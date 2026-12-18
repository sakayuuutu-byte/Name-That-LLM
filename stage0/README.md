# Plan B, stage 0: how close can generated text get to the host's? (2026-12-18)

Tools:
- `style.py`: about 30 style features that do not depend on topic.
- `exp33_hostlike_protocol.py`: host vs pool groups. Output in `out/` and `exp33_output.txt`.
- `exp33b_never_in_host.py`: characters the host avoids.
- `exp33c`: Claude, prompts near the host's vs other prompts. Output in `exp33c_output.txt`.
- `hostlike_check.py`: the checker for new batches.

The measure: a logistic regression on style features, host passages (150 per model) vs 300 pool passages, 5-fold. AUC 0.5 means the style cannot tell them apart.

## Findings
1. **No public recipe reproduces the host.** Best source per model:
   - Claude: 0.54–0.68 (kaanefekeles: anthropic batch API, host_exact instruction, no system prompt).
   - GLM: 0.65–0.70.
   - Kimi: 0.66 (reasoning **high**, Moonshot first party).
   - Qwen: 0.66.
   - Gemini: 0.69–0.74.
   - GPT: 0.69–0.75 (openai-batch best).
   - The median source is at 0.70–0.86.
2. **The recorded protocol fields explain little.** By source, relative to each model's median:
   - Paraphrased instructions are worse (+0.067).
   - host_exact instructions are consistent (−0.010, sd 0.022).
   - System prompt and reasoning fields move ±0.02.
   - Route matters for some labs: first-party batch APIs are best for Claude and GPT; resellers ("openrouter_paid", "proxy", free benchmark routes) are worst; Kimi with reasoning high is best and off is worst.
3. **Shifts common to every lab:** compared with even the best sources, host passages use
   - more "we/our/us" (0.64–0.86 vs 0.36–0.57 per 100 words) and "you" (GPT, Kimi),
   - longer sentences (GPT, Gemini, Kimi), more semicolons, and more "not X but Y",
   - about half the digits, and fewer parentheses, asterisks, exclamation marks, slashes and en dashes.

   The same shift in all six labs points to the host's prompts or instructions (or a host-side filter), not to model settings.
4. **Prompts near the host's do not close the gap for Claude** (same source and recipe): AUC 0.57–0.69 near vs 0.54–0.66 other. Copying topics is not enough; the missing piece is how the host asked.

## What this means for stage 1 (pilot, about $2–5)
- Fix the recipe from finding 2: no system prompt, host_exact-style instruction, default sampling, first-party API, Kimi reasoning high.
- Test **instruction variants** that could produce finding 3 (e.g. an audience or voice line, "we" framing, a no-numbers or no-lists rule).
  - 20 prompts × 3 to 4 variants × hard sibling labs (GPT trio, Gemini 3.6/3.7/3.8, GLM pair).
  - Score each batch with `hostlike_check.py`.
- Go on to stage 2 only if a variant brings the AUC clearly below the best public source for that lab (e.g. GPT < 0.65).
