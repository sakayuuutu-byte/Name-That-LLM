# 「同じ会社の公開モデル」で文章のなじみ具合を測る手順書（PC 用）

## これは何をするのか

- 上位の手法は、GLM や Kimi の文章を **本人（同じモデル）の公開重み** に読ませ、「どれだけ自然に感じるか」で見分けています。
- GPT・Gemini・Claude は重みが公開されていないので、この方法が使えません。
- そこで、**同じ会社が出している公開モデル** で代わりに測ります。今回は Google の **Gemma** です（Gemini 系4クラスの見分けを狙います）。
  - OpenAI の gpt-oss は PC の GPU（8GB）に載らないので、効果が見えたら後で Colab で試します。
- 比較の基準として、**Qwen3-1.7B**（速度テストでダウンロード済み）にも同じ文章を読ませます。「Gemma にとってだけ特に自然」かどうかを見るためです。
- 対象は train の 2,699 文章です。出てきた数値（特徴量）を私が評価して、スタックに足して伸びるかを確かめます。

**所要時間の目安：** 準備に15分（Gemma のダウンロード約9GBを含む）、実行に20〜40分。

---

## 1. Gemma を使えるようにする（初回だけ）

Gemma は無料ですが、**Google の利用規約への同意** が必要です。

1. **Hugging Face のアカウントを作ります**（無料）。https://huggingface.co/join
2. ログインした状態で https://huggingface.co/google/gemma-3-4b-pt を開き、ページ上部の **「Acknowledge license」**（利用規約に同意）を押して、表示に従って同意します。
   - 「Access granted」などと表示されれば OK です。数分かかることもあります。
3. **アクセストークン（合言葉）を作ります。**
   1. https://huggingface.co/settings/tokens を開き、「Create new token」を押します。
   2. 種類は **「Read」** を選び、名前は何でも構いません（例：`ntl`）。作成を押します。
   3. 表示された `hf_...` で始まる文字列をコピーします。
   - **このトークンは、チャットには絶対に貼らないでください。** PC の中でだけ使います。
4. PowerShell で環境を有効にしてから、ログインします。

```powershell
cd C:\ntl
```

```powershell
.\venv\Scripts\Activate.ps1
```

```powershell
hf auth login
```

「Enter your token」と聞かれたら、コピーしたトークンを貼り付けて Enter を押します。
- 画面には何も表示されませんが、入力はされています。
- 「Add token as git credential?」と聞かれたら `n` で構いません。
- `hf` が見つからないと言われた場合は、代わりに `huggingface-cli login` を実行してください。

## 2. スクリプトを置く

次の URL を開いて、右上の「Download raw file」でダウンロードし、`C:\ntl` に置きます。

https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/reader/pc_family_lm.py

`train.csv` は仕上げ学習のときに `C:\ntl` に置いたものをそのまま使います。

## 3. 実行する

電源アダプターをつなぎ、スリープしない設定のまま実行してください。

```powershell
python pc_family_lm.py --csv train.csv --out family_lm
```

**表示の流れ：**
1. `gemma3_4b: loaded ...`：Gemma の読み込み。初回はダウンロードがあるので時間がかかります。
2. `gemma3_4b: 1600/2699  5.2 min` のような途中経過。
3. `gemma3_4b: done in ... min`：Gemma が完了。
4. 同じことを `qwen3_17b`（基準のモデル）でもやります。
5. `ALL DONE` が出たら完了です。

途中で止まった場合は、同じコマンドをもう一度実行してください。終わったモデルは飛ばして、続きから始まります。

## 4. 結果を送ってください

`C:\ntl\family_lm` フォルダに、次の2つの CSV ができています。
- `features_gemma3_4b.csv`
- `features_qwen3_17b.csv`

仕上げ学習のときと同じように、GitHub の画面（ブランチ `claude/compassionate-brown-rtefwa`）の「Add file」→「Upload files」から上げてください。上げたら、チャットで教えてください。

---

## （余力があれば）もっと大きな Gemma でも測る

12B 版の Gemma は、4bit に圧縮すると約7GB で、8GB の GPU にぎりぎり載る見込みです。小さい版で兆しが見えたら、こちらも試す価値があります。

```powershell
python pc_family_lm.py --csv train.csv --out family_lm --models gemma3_12b=google/gemma-3-12b-pt --bs 1
```

アクセスを断られた場合は、https://huggingface.co/google/gemma-3-12b-pt でも「Acknowledge license」を押してください。

## 困ったとき

| 症状 | 対処 |
|---|---|
| `401` / `403` / `gated repo` / `Access to model ... is restricted` | 手順1の「同意」と「ログイン」ができていません。同意直後は数分待ってから再実行してください。 |
| `out of memory` | 末尾に `--bs 1` を付けて再実行します。 |
| `Unrecognized configuration` などモデルの種類のエラー | `pip install -U transformers` を実行してから再実行してください。 |
| その他のエラー | 赤い文字の最後の10〜20行を貼ってください（トークンが写っていないか確認してから）。 |
