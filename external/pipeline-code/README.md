# Name That LLM: solution code, configs and train predictions

Companion files for our write-up in the competition forum. Reader, ATLAS and probe weights are in the dataset `siddhantrajhans/name-that-llm-pipeline-weights`.

Labels are in alphabetical order everywhere (`claude-fable-5` first, `qwen3.8-max` last); each `oof__*.npz` stores the order as `labels`.

## The final entry (s1set4q4ln, public LB 0.725 to 0.727)

| Step | Files |
|---|---|
| Readers | `infer_lora.py` (stage-1 readers q14_seth, q38_mixs1, q25_v5e2s1, q14_gfls1, q8_mixs1; settings in `<name>__args.json`) |
| n-gram | `infer_ngram.py` |
| Prompt groups | `qwen_groups.py` (alexchilton's, unchanged) |
| Stacker | `s1set4_C0.1_stack.json` |
| GLM-5.3 and GLM-5.3-Flash fusion with the PB115 head | `ll_member.py`, `pbfeat.py`, `s1set4pb_C0.1_glm.json`, `pb_train_chatc.parquet`, `flash__*`, `glm53__*` |
| Kimi-K3 fusion | `ll_member.py`, `kimi_fusion_s1set4pb.json`, `kimi_prefix.txt` |
| ATLAS family fusions | `atlas_member2.py`, `atl_fusion_s1_s1set4_t4.json`, `atl_fusion_avg14g_s1set4_t4.json`, `atl_ref16_t4.npz`, `atl_ref16_14g.npz` |
| Late Qwen3.8-27B reader at 0.2 | `infer_lora5.py`, `q38r__args.json` (weights `q38r__full.pt`) |
| Everything in order | `run_cell.py`, the notebook's run cell |

## The newer likelihood readers (entries d9i and d9t)

| Step | Files |
|---|---|
| GLM-5.3 int4, layer-streamed | `glm_reader.py`, `glm_stage.py`, `glm_prefix_ids.txt`, `s1set4pb4_C0.1_glm.json`, `pb_train_int4_d9.parquet` |
| Kimi-K3 INT3, layer-streamed, with the layer-69 probe | `kimi_reader.py`, `kimi_stage.py`, `kint3_fusion_d9i_top3_kp69.json` (probe weights `kprobe_d9_69_c01.npz`) |
| Fusion step with both readers | `ll_member_k3.py` |
| Public 27B reader in place of ours (d9t) | `t6a_reader.py` (tarunnn123's, adapted; changes listed in its header) |

## Train predictions

| Files | What they are |
|---|---|
| `oof__<member>__stage1_on_train.npz` | Log-probabilities of each stage-1 reader on all 2,699 train rows (`ids`, `lp`, `labels`); the stacker is fitted on them. q14_seth, q25_v5e2 and q14_gfl never see train.csv, so their predictions are out of sample. q38_mix and q8_mix mix train.csv into stage 1, so theirs are assembled from five runs, each scoring the prompt fold it held out; the shipped `q38_mixs1__full.pt` and `q8_mixs1__full.pt` are a sixth run that mixes in all five folds. |
| `oof__q38r4__oof.npz`, `oof__q38r4__stage1_on_train.npz` | The late 27B reader: out-of-fold after stage 2 (5 prompt-grouped folds), and stage 1 alone |
| `pb_train_*.parquet` | Per-passage likelihood statistics on the train rows, keyed by `id`; join the labels from train.csv |

## Other files

| Files | What they are |
|---|---|
| `*_stack.json`, `*_glm.json`, `kimi_fusion_*.json`, `atl_fusion_*.json`, `glm_fusion_own*.json` | Stacker and fusion configs of the final entry and of earlier entries |
| `infer_lora5.py`, `glm_member2.py`, `twin.py`, `atlas_member.py` | Scripts the notebook also writes out: the NF4 reader path, the GLM fusion of earlier entries, prompt-cluster centring (off in the final entry), ATLAS version 1 |
| `*__ref.npz`, `atl_ref16*.npz`, `i4reh_rows.npz`, `check_l63_mean.npy` | Reference outputs on a few train rows, for checking that a re-run matches |
| `flash__*`, `glm53__*` | Tokenizer and config files of GLM-5.3-Flash and GLM-5.3, unchanged |
| `glm_prefix_ids.txt`, `kimi_prefix.txt`, `kimi_rows_top*.txt` | Prompt prefixes and row lists used by the likelihood steps |

Not included: competition passages, labels or token ids. The compiled llama.cpp scorer and the base-model copies come with the runnable notebook, which we will publish once its exact build has a board score.

## Licence and credits

Our code and files are released under Apache-2.0 (LICENSE). `qwen_groups.py` is alexchilton's (Apache-2.0), copied unchanged. `t6a_reader.py` is adapted from tarunnn123's notebook ntl-27b-reader-on-2x-t4-run-6a-closest (Apache-2.0). `pbfeat.py` reproduces the public PB115 feature code (LumiBee's spec, lumibee/ntl-prefixb-full-115, CC0; feature code from estopadilla's GLM likelihood notebooks and the public v1_token_features.py). The ATLAS scripts implement the design of josephadamski91's public bundle ntl-atlas-qwen3-8b-v1.
