# 自分の PC で「Gemini 専用の読み手」を作る手順書

## これは何をするのか

- 強い土台（tbn12321 の予測の組み合わせ）の一番の弱点は Gemini 同士の取り違えです。
  - 特に **gemini-3.7-flash** は 45% しか当たっていません。
  - 3.7 と 3.8 の取り違えだけで、93 件あります。
- そこで、**Gemini の4モデル（3.1-pro / 3.6 / 3.7 / 3.8-flash）だけを見分ける小さな読み手**を作ります。
- 学習には、公開の文章集（Open Pool）から選んだ **16,000 文章**を使います（1モデル4,000文章）。
  - 主催者の train.csv にある文章は取り除いてあります。
  - 同じお題を複数の Gemini が書いた文章を優先して選んでいます。こうすると、お題の違いではなく書き手の違いを学ぶようになります。
- 主催者の train.csv は学習に**一切使いません**。
  - 最後に、train.csv の全2,699文章を予測させます。これは読み手がまだ見たことのない文章なので、そのまま公平な答え合わせに使えます。
- 使うモデルは、PC にダウンロード済みの **Qwen3-1.7B-Base** です（4bit 圧縮＋LoRA。案B と同じ作り方）。

**所要時間の目安（RTX 4060 Laptop）：** 約 **1〜1.5 時間**
- 学習：約960ステップ
- 予測：数分

**途中で止まった場合：**
- 学習が終わる前に止まったときは、最初からやり直しになります。
- 学習が終わった後（`gemini_reader.safetensors` ができた後）に止まったときは、同じコマンドを実行すれば予測だけやり直します。

> 速度テストのときに作った `C:\ntl` の環境を、そのまま使います。

---

## 1. 必要なファイルを `C:\ntl` に集める（3つ）

| ファイル | 入手先 |
|---|---|
| `pc_gemini_reader.py` | https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/reader/pc_gemini_reader.py |
| `gemini_pool.parquet`（約5MB） | https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/gemini_set/gemini_pool.parquet |
| `train.csv` | 仕上げ学習のときに置いたものがあれば、それを使います。なければ https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/train.csv |

それぞれの URL を開き、右上のダウンロードボタン（「Download raw file」）を押して、`C:\ntl` に保存します。

PowerShell で、そろっているか確認します。

```powershell
cd C:\ntl
```

```powershell
dir
```

## 2. 環境を有効にする

```powershell
.\venv\Scripts\Activate.ps1
```

行頭に `(venv)` が付けば OK です。

学習用の文章ファイル（.parquet）を読むためのソフトを1つ入れます（初回だけ）。

```powershell
pip install pyarrow
```

## 3. まず数分の試運転（動くかの確認だけ）

400文章だけで、ごく短く学習から予測まで通します。

```powershell
python pc_gemini_reader.py --pool gemini_pool.parquet --train_csv train.csv --out out_gem_test --limit 400
```

- 最後に `ALL DONE` と出れば OK です。
- このときの成績は、学習量が少ないので気にしなくて大丈夫です。
- 終わったら、試運転用のフォルダ `out_gem_test` は消してかまいません。

## 4. 本番の学習

```powershell
python pc_gemini_reader.py --pool gemini_pool.parquet --train_csv train.csv --out out_gem
```

途中では、次のような行が出続けます。

```
[  12.3 min] step 180/959 loss 1.2345 eta 52 min
```

- `eta` は残り時間の目安です。
- `loss`（間違いの大きさ）は、最初は 1.38 前後です。少しずつ下がれば学習が進んでいます。
- 実行中は PC がスリープしないようにしてください（電源につなぎ、ふたを閉じない）。

最後に次の2行が出ます。この2つの数字を教えてください。

```
held-out pool check (4 Gemini classes, chance 0.25): BA 0.xxxx
train.csv Gemini rows (never trained on): BA 0.xxxx on 600 rows
```

- 4つのうち1つを当てる問題なので、でたらめに答えた場合は 0.25 です。
- 2行目が大事な数字で、主催者の文章で何割当たったかを示します。

## 5. 結果を GitHub に上げる

`C:\ntl\out_gem` の中の次の3つを、GitHub のブランチ `claude/compassionate-brown-rtefwa` の **`out_gem` フォルダ**に上げてください（「Add file → Upload files」）。

- `gemini_train_lp.npz`（予測。小さいファイルです）
- `report.json`
- `log.txt`

`gemini_reader.safetensors`（学習した重み）は GitHub に上げなくて大丈夫です。PC に残しておいてください。効果があった場合にだけ、本番のノートで使います。

---

## うまくいかないとき

| 症状 | 対処 |
|---|---|
| `CUDA out of memory` | 末尾に `--bs 2 --accum 8` を付けて、同じコマンドをやり直します（学習の中身は同じで、メモリだけ減ります） |
| `file not found` | 表示されたファイルが `C:\ntl` にあるか、名前が合っているか（`(1)` などが付いていないか）を確認します |
| `No CUDA GPU visible` | 速度テストの手順書の「GPU が見えない場合」を見てください |
| 途中で PC が止まった | 同じコマンドをもう一度実行します |

## （任意）余裕があれば：大きいモデル（8B）でも作る

1.7B で手応えがあった場合だけ、寝ている間などに大きいモデルで作り直すと、さらに良くなる可能性があります（約4〜5時間）。

```powershell
python pc_gemini_reader.py --pool gemini_pool.parquet --train_csv train.csv --out out_gem8b --model Qwen/Qwen3-8B-Base --keep 24
```
