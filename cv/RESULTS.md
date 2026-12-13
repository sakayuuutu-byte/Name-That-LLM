# Local CV results (prompt-grouped 5-fold, balanced accuracy)

Data: `external/pipeline-code` (siddhantrajhans/name-that-llm-pipeline-code, Apache-2.0).
Robust eval: m = passages kept per prompt (18 or 3); a = Dirichlet alpha of the model mix
(None = even, 5 = uneven, 1 = very uneven); 20 draws each.

## exp1: reproduce
| member | BA |
|---|---|
| q14_seth / q38_mix / q25_v5e2 / q14_gfl / q8_mix | 0.649 / 0.622 / 0.587 / 0.621 / 0.614 (matches write-up) |
| plain sum | 0.656 |
| LR stacker on summed log-probs (C 0.1, balanced) | 0.690 |

## exp2: Sinkhorn and GLM features
| model | even | m18 a1 | m3 a1 | Sinkhorn 3 iters, m3 a1 |
|---|---|---|---|---|
| stacker | 0.693 | 0.698 | 0.718 | 0.659 |
| + 8 selected GLM features | 0.725 | 0.731 | 0.724 | 0.684 |
| + 0.2 x late 27B | 0.742 | 0.749 | 0.747 | 0.696 |

- Sinkhorn gains nothing on an even mix and loses 2-6 points on uneven mixes -> Private risk.
- GLM likelihood features: +0.03, stable in every condition. 27B late reader: +0.017.

## exp3: GLM likelihood coverage (rows ranked by stacker GLM-likeness, as the notebook's queue)
| coverage | 0% | 20% | 40% (notebook) | 60% | 100% |
|---|---|---|---|---|---|
| BA | 0.690 | 0.736 | 0.735 | 0.732 | 0.728 |

All true glm/flash/fable rows are already inside the top 40%. Reading more rows does not help
(slightly hurts), so speeding GLM up to raise coverage is not worth it. 20% coverage looks enough
-> the saved GLM time can go to another stage (Kimi).

## exp4: per-class recall (stack + GLM + 0.2 x 27B, BA 0.742; family accuracy 0.903)
Weakest: gemini-3.7-flash 0.50 (<-> 3.8-flash; 3.7 API calls were routed to 3.8, likely a noise floor),
kimi-k3 0.55 (-> gpt-5.5, fable), gemini-3.8-flash 0.63, claude-fable-5 0.63 (-> glm), gpt-5.6 trio 0.66-0.73.
The 0.734 notebook has no Kimi likelihood stage; Kimi is the clearest open target.

## exp5: robust candidates (stack + GLM base; even / uneven mixes, 18 or 3 per prompt)
| variant | m18 even | m18 a1 | m3 even | m3 a1 |
|---|---|---|---|---|
| stack + GLM | 0.725 | 0.731 | 0.720 | 0.724 |
| + cross-fitted class offsets | 0.720 | 0.725 | 0.716 | 0.720 |
| + 0.1 x late 27B (q38r4) | 0.732 | 0.740 | 0.728 | 0.736 |
| + 0.2 x late 27B | 0.742 | 0.749 | 0.739 | 0.747 |
| + 0.3 x late 27B | 0.746 | 0.754 | 0.745 | 0.751 |
| + 0.5 x late 27B | 0.745 | 0.757 | 0.743 | 0.740 |

- Class offsets lose ~0.005 everywhere: the stacker is already class-balanced, nothing left to correct.
- The late 27B reader gains +0.017..0.021 in every condition, flat between w 0.2 and 0.3 (robust choice: 0.2).
  The write-up saw +0.0075 CV / +0.002 board on its own stack, so expect a much smaller LB gain.

## exp6 — exact V1 features vs proxy (cv/exp6_exact_pb115.py)
Exact file: lumibee/ntl-prefixb-full-115 (paired_token_features.parquet, the 61 features the 0.734 notebook's V1 stage reads; 2699 train rows).
Same-named columns in the proxy parquet correlate only ~0.51–0.56 with the exact ones (different quantisation / prefix), so they are not the same measurements.
Stacker + features, 3 fold seeds:

| | full | m3 even | m3 α=5 | m3 α=1 |
|---|---|---|---|---|
| stacker | 0.690 | 0.695 | 0.682 | 0.677 |
| + proxy int4_d9 | 0.717 | 0.719 | 0.714 | 0.690 |
| + proxy chatc | 0.707 | 0.711 | 0.706 | 0.690 |
| + exact61 | 0.715 | 0.718 | 0.706 | 0.710 |

Size of the GLM gain matches (+0.025), so earlier conclusions about "GLM helps" hold; setting-level conclusions should be redone on the exact file.
