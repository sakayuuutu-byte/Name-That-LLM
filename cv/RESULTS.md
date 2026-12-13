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

## exp7 — V1 settings with the notebook's own stage code (cv/exp7_v1_settings.py, base = stacker)
Real: PB-115 head (cross-fitted), compute_hybrid_delta, W/entropy_ref from ll_model.json, top-cover selection, tail ramp. Not real: base logits; time limits ignored. 3 seeds × 6 test-like conditions, paired against ref (alpha .35, ramp 0, cover .40).
```
base=stack  mean BA per condition (m = answers per prompt, a = Dirichlet mix, None = even)
alpha ramp cover |  m18/aNone     m18/a5     m18/a1   m3/aNone      m3/a5      m3/a1 |   mean  diff_vs_ref ± 2se
 0.00 0.00  0.00 |     0.6897     0.6925     0.6881     0.6824     0.6938     0.6976 | 0.6909  -0.0441 ± 0.0038
 0.00 0.00  0.20 |     0.7345     0.7359     0.7316     0.7264     0.7355     0.7427 | 0.7344  -0.0005 ± 0.0022
 0.20 0.00  0.20 |     0.7347     0.7360     0.7311     0.7267     0.7359     0.7447 | 0.7349  -0.0001 ± 0.0017
 0.35 0.00  0.20 |     0.7346     0.7359     0.7320     0.7273     0.7340     0.7457 | 0.7350  +0.0000 ± 0.0016
 0.50 0.00  0.20 |     0.7344     0.7351     0.7322     0.7268     0.7331     0.7440 | 0.7342  -0.0007 ± 0.0018
 0.00 0.00  0.30 |     0.7337     0.7361     0.7315     0.7252     0.7360     0.7428 | 0.7343  -0.0006 ± 0.0021
 0.20 0.00  0.30 |     0.7349     0.7374     0.7318     0.7262     0.7371     0.7456 | 0.7356  +0.0007 ± 0.0015
 0.35 0.00  0.30 |     0.7354     0.7375     0.7328     0.7273     0.7358     0.7460 | 0.7359  +0.0009 ± 0.0012
 0.50 0.00  0.30 |     0.7346     0.7370     0.7333     0.7270     0.7354     0.7451 | 0.7355  +0.0006 ± 0.0016
 0.00 0.00  0.40 |     0.7322     0.7347     0.7280     0.7230     0.7360     0.7433 | 0.7330  -0.0020 ± 0.0020
 0.00 0.10  0.40 |     0.7326     0.7349     0.7281     0.7236     0.7362     0.7435 | 0.7332  -0.0017 ± 0.0020
 0.20 0.00  0.40 |     0.7338     0.7366     0.7290     0.7246     0.7375     0.7447 | 0.7345  -0.0005 ± 0.0010
 0.20 0.10  0.40 |     0.7339     0.7367     0.7289     0.7248     0.7379     0.7450 | 0.7346  -0.0003 ± 0.0009
 0.35 0.00  0.40 |     0.7345     0.7369     0.7299     0.7263     0.7365     0.7452 | 0.7349  +0.0000 ± 0.0000  <- ref
 0.35 0.10  0.40 |     0.7344     0.7367     0.7299     0.7268     0.7365     0.7452 | 0.7350  +0.0001 ± 0.0002
 0.50 0.00  0.40 |     0.7340     0.7368     0.7307     0.7266     0.7362     0.7442 | 0.7349  -0.0001 ± 0.0010
 0.50 0.10  0.40 |     0.7341     0.7368     0.7311     0.7265     0.7360     0.7443 | 0.7349  -0.0000 ± 0.0013
 0.00 0.00  0.60 |     0.7269     0.7295     0.7224     0.7192     0.7345     0.7341 | 0.7279  -0.0070 ± 0.0026
 0.00 0.10  0.60 |     0.7282     0.7303     0.7237     0.7198     0.7352     0.7346 | 0.7287  -0.0062 ± 0.0026
 0.20 0.00  0.60 |     0.7300     0.7325     0.7257     0.7211     0.7359     0.7368 | 0.7304  -0.0045 ± 0.0019
 0.20 0.10  0.60 |     0.7311     0.7333     0.7264     0.7225     0.7371     0.7405 | 0.7320  -0.0030 ± 0.0015
 0.35 0.00  0.60 |     0.7318     0.7335     0.7277     0.7238     0.7349     0.7415 | 0.7323  -0.0027 ± 0.0012
 0.35 0.10  0.60 |     0.7322     0.7341     0.7280     0.7243     0.7345     0.7403 | 0.7322  -0.0027 ± 0.0013
 0.50 0.00  0.60 |     0.7318     0.7344     0.7291     0.7240     0.7346     0.7394 | 0.7323  -0.0027 ± 0.0018
 0.50 0.10  0.60 |     0.7318     0.7347     0.7296     0.7240     0.7337     0.7400 | 0.7324  -0.0026 ± 0.0018
 0.00 0.00  1.00 |     0.7212     0.7231     0.7171     0.7167     0.7284     0.7273 | 0.7225  -0.0125 ± 0.0043
 0.00 0.10  1.00 |     0.7227     0.7240     0.7183     0.7168     0.7302     0.7294 | 0.7237  -0.0112 ± 0.0042
 0.20 0.00  1.00 |     0.7250     0.7274     0.7245     0.7179     0.7329     0.7348 | 0.7275  -0.0075 ± 0.0033
 0.20 0.10  1.00 |     0.7284     0.7307     0.7260     0.7204     0.7357     0.7415 | 0.7308  -0.0042 ± 0.0029
 0.35 0.00  1.00 |     0.7301     0.7323     0.7292     0.7229     0.7351     0.7428 | 0.7324  -0.0025 ± 0.0028
 0.35 0.10  1.00 |     0.7317     0.7340     0.7313     0.7244     0.7351     0.7424 | 0.7334  -0.0015 ± 0.0027
 0.50 0.00  1.00 |     0.7316     0.7342     0.7320     0.7253     0.7347     0.7430 | 0.7338  -0.0012 ± 0.0027
 0.50 0.10  1.00 |     0.7316     0.7345     0.7325     0.7248     0.7346     0.7423 | 0.7337  -0.0013 ± 0.0027
```
