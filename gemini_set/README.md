# Gemini-only training set (for reader/pc_gemini_reader.py)

16,000 passages (up to 4,000 each of gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash),
selected by `reader/make_gemini_set.py` from the Name That LLM Open Pool by crtproduction
(kaggle.com/datasets/crtproduction/name-that-llm-open-pool, CC-BY-SA-4.0), which aggregates the community datasets below.
Released here under CC-BY-SA-4.0. Texts that appear in the competition's train.csv were removed.

Column `hold`: 10% of prompt groups kept out of training, used only as a check.

## Source datasets (Kaggle), licence and number of rows

| dataset | licence | rows |
|---|---|---|
| adisak/name-that-llm-generated-passages-18-models | CC BY 4.0 | 3730 |
| kirderf/ntl-proxy-gens | CC0 | 2141 |
| alperen5252525/ntl-vertex-gemini-proxy-gpt-generations | Attribution 4.0 International (CC BY 4.0) | 1781 |
| markbarney/ntl-matched-passages-five-models-1k | CC BY-SA 4.0 | 999 |
| kirderf/ntl-stage1-proxy | CC0 | 979 |
| harshitkmr/ntl-google-gen-v1 | Attribution 4.0 International (CC BY 4.0) | 842 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | CC BY 4.0 | 820 |
| lucasboesen/ntl-free-proxy-generations | Attribution 4.0 International (CC BY 4.0) | 730 |
| c0nn1e/ntl-gemini-37-38-flash-matched-pairs | CC-BY-SA-4.0 | 545 |
| nischaydnk/ntl-topic-synthetic-18llms | CC0 | 453 |
| abhinavsaipodugu/ntl-proxy-gpt-gemini-passages | Attribution 4.0 International (CC BY 4.0) | 389 |
| chosunghwan/ntl-gemini-new-prompts | Attribution 4.0 International (CC BY 4.0) | 327 |
| davidpiln/ntl-vertex-gemini-gen | Attribution 4.0 International (CC BY 4.0) | 306 |
| drjcfmd/ntl-generated-v2 | CC-BY-SA-4.0 | 289 |
| alessandrolair/ntl-kaggle-benchmarks-generated-passages | Attribution 4.0 International (CC BY 4.0) | 284 |
| coltondowning/ntl-panel-completion | CC0 | 233 |
| vbandaru/ntl-extra-passages-w05 | Attribution 4.0 International (CC BY 4.0) | 166 |
| mathleteutd/ntl-12-model-proxy-passages | Attribution 4.0 International (CC BY 4.0) | 160 |
| kilupy/ntl-18-model-corpus | CC BY 4.0 (stated in the dataset README; Kaggle licence field unset) | 146 |
| jadkutbi/ntl-own-proxy-generations | Attribution 4.0 International (CC BY 4.0) | 94 |
| asiralabi/ntl-src | CC-BY-SA-4.0 | 74 |
| alperen5252525/ntl-public-passage-pool-v1 | CC-BY-SA-4.0 | 60 |
| ziyuzhou1207/ntl-zz-proxy-generations | Attribution 4.0 International (CC BY 4.0) | 59 |
| simonrba/ntl-pool-extra | CC-BY-SA-4.0 | 58 |
| prvsiyan/ntl-own-prompt-generations-v1 | CC-BY-SA-4.0 | 55 |
| vidhikishorwaghela/ntl-own-proxy-generations | Attribution 4.0 International (CC BY 4.0) | 49 |
| abdullah1afify/ntl-generations | Attribution 4.0 International (CC BY 4.0) | 43 |
| earthmaker/ntl-own-prompt-generations | Attribution 4.0 International (CC BY 4.0) | 39 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | CC0-1.0 | 35 |
| haileycheng/name-that-llm-same-prompt-passages | Attribution 4.0 International (CC BY 4.0) | 34 |
| rainycloudss/ntl-free-proxy-fresh-prompts | Attribution 4.0 International (CC BY 4.0) | 32 |
| aswathvanan/ntl-proxy-passages | CC-BY-SA-4.0 | 19 |
| willrice/name-that-llm-openrouter-harvest | Attribution 4.0 International (CC BY 4.0) | 15 |
| zitaoxu2002/ntl-proxy-passages-pre-ruling | Attribution 4.0 International (CC BY 4.0) | 11 |
| illiadolenko/ntl-generated-corpus-v1 | CC0-1.0 | 2 |
| zeminglii/ntl-own-exact-route-generations | Attribution 4.0 International (CC BY 4.0) | 1 |
