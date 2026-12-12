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
