# ライセンス監査 (0.737 写し = sakayuya/ntl-0737-kirilltym, 2026-12-14)

Kaggle API の metadata で、25 個の入力のライセンスを確認した結果。

## 問題なし (ライセンス明記)
| 入力 | ライセンス |
|---|---|
| teddybrown414/glm53-user-prefix-likelihood-ntl-train | CC BY 4.0 |
| siddhantrajhans/name-that-llm-pipeline-code | Apache-2.0 |
| sanpier/ntl-classlm-gpt4 | Apache-2.0 |
| lumibee/ntl-prefixb-full-115 | CC0 |
| nishantdahal/ntl-handwriting-blend | CC BY-SA 4.0 |
| dhruvtibarewal/nlm-l24-adapters-v5 | MIT |
| lightningv08/ntl-olmo2-native24-final-inference-assets | Other: 説明文に部品ごとの表 (Apache 2.0 / CC BY-SA 4.0 ほか)。PriorLabs の非商用部品を含むが、0.737 のコードからは参照なし |
| qwen-lm の各モデル (Qwen3 4B/8B/14B, Qwen3-Embedding-8B, Qwen2.5-14B) | Apache 2.0 |
| alexchilton/llama-3-1-8b-base | Llama 3.1 Community License (説明文に明記、LICENSE 同梱) |
| rameshln/ntl-glm53-int4-store (p1–p6) | GLM-5.3 License (説明文に明記、LICENSE 同梱) |
| estopadilla/ntl-glm-prefix-ab (ノートブック出力) | 公開ノートブック (Kaggle 既定 Apache 2.0) |

## 表記なし → 対処あり
| 入力 | 状態 | 対処 |
|---|---|---|
| jinghengwu/ntl-flash-iq3xxs-segs | Unknown、説明なし | atsushimatsumura/glm53-flash-iq3xxs-segs に差し替え |
| jinghengwu/ntl-glm53-iq3xxs-segs-a | Unknown、説明なし | atsushimatsumura/glm53-iq3xxs-segs-a に差し替え |
| jinghengwu/ntl-glm53-iq3xxs-segs-b | Unknown、説明なし | atsushimatsumura/glm53-iq3xxs-segs-b に差し替え |

atsushimatsumura の 3 つは、説明文によれば jinghengwu の「バイト単位の複製でファイル名も同じ」です
(容量も 117.4 / 144.7 / 132.7 GB で一致)。また「GLM-5.3 / Flash は Z.AI の MIT License、LICENSE 同梱」と明記されています。
→ 差し替えるだけで、点数はまったく変わらないはずです。

## 表記なし → 代わりなし (本当のリスク)
| 入力 | 状態 | 使い道 |
|---|---|---|
| nuridudak/ntl-q14-lora-v4 | Other なのに説明が空 | 読み手 `n14b_clean` の LoRA 2 本のうち 1 本 (重み 0.72)。この読み手の全体重みは 2.5 で、6 つの読み手の中で 2 番目に大きい |

ミラー版 (scuthyx/ntl-q14-lora-v4) も「元のライセンス不明」と書いています。
外す場合は `n14b_clean` の adapters を `[N14B]` だけにし、重みを `[1.0]` にします。点数への影響は手元では測れず、LB で測るしかありません
(#762971 によれば、ライセンスなしの入力をまとめて外すと 0.006〜0.017 下がります)。

## 方針
- 運営の回答が出るまでは今のままにします。
- 「ライセンスなしは対象外」と出たら、(1) jinghengwu → atsushimatsumura に差し替え (点数は変わらない)、(2) q14-lora-v4 を外す。
- (1) は今すぐやっても損がないので、robust-0737 (2 枠目) を作るときに一緒に入れるのがおすすめです。

## Added for robust-kimi-0737 (2026-12-14)
- Model `andy2709/kimi-k3-int3-t4` (8 instances, p7 at version 2): licence "Other (specified in description)"; the
  description reproduces the Kimi K3 License (permissive, MIT-style grant) and ships it as `LICENSE` in every instance. OK.
- The GLM-5.3 int4 store (rameshln) and `siddhantrajhans/name-that-llm-pipeline-code` (Apache-2.0) were already inputs.

## robust-v27 (kirilltym V27 via evgendvorkin V44, 35 inputs; 2026-12-14)
- Same three unlicensed `jinghengwu/*iq3xxs-segs*` inputs as before -> swapped for the byte-identical atsushimatsumura copies (`kaggle_push.py --swap`).
- New vs robust-0737: `harshitakumari256/ntl-atlas-bundle` (CC-BY-SA-4.0), `siddhantrajhans/name-that-llm-pipeline-weights` (Apache-2.0),
  `andy2709/kimi-k3-int3-t4` (Kimi K3 License). All OK. `nuridudak/ntl-q14-lora-v4` (empty description) remains the one open risk.
