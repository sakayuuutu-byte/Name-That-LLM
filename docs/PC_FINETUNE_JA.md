# 自分の PC で「読み手の仕上げ学習」を回す手順書

## これは何をするのか

- Kaggle で公開の文章集（Open Pool）を使って学習した **案B の読み手** を出発点にします。
- それを **主催者の train（2,699文章）** で追加学習（仕上げ）します。tbn さんが「効いた」と言っていた方法です。
- 公平に評価するため、train を **プロンプト単位で5つの組** に分けます。
  - 1つの組を「答え合わせ用」として残し、残り4組で仕上げ学習をします。
  - これを5回くり返すと、全2,699文章に「自分を学習に使っていないモデルの予測」がそろいます。
  - 同じお題（プロンプト）の文章は必ず同じ組に入るので、お題の内容を丸暗記して得をすることがありません。
- 最初に「仕上げ前の読み手を、PC の4bit圧縮モデルに載せた場合の成績」も測ります。圧縮の影響を確認するためです。

**所要時間の目安（RTX 4060 Laptop）：** 全部で **3〜4時間**
- 仕上げ前の採点：約15分
- 1つの組の仕上げ：約35分。これを5回くり返します。

**途中で止まった・止めた場合：** 同じコマンドをもう一度実行すれば、終わった組は飛ばして続きから再開します。

> 速度テストのときに作った `C:\ntl` の環境と、ダウンロード済みのモデル（Qwen3-8B-Base）をそのまま使います。

---

## 1. 必要なファイルを `C:\ntl` に集める（4つ）

| ファイル | 入手先 |
|---|---|
| `pc_finetune.py` | GitHub：https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/reader/pc_finetune.py |
| `folds_prompt5.csv` | GitHub：https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/reader/folds_prompt5.csv |
| `train.csv` | GitHub：https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/train.csv |
| `reader_trainable.safetensors`（約117MB） | Kaggle：あなたの非公開ノート「NTL reader stage1 planB」（`sakayuya/ntl-reader-stage1-planb`）の **Output** |

- **GitHub の3つ：** URL を開いて、右上のダウンロードボタン（「Download raw file」）を押します。
- **Kaggle の1つ：**
  1. Kaggle にログインし、https://www.kaggle.com/code/sakayuya/ntl-reader-stage1-planb を開きます。
  2. **Output** タブ（または右側の「Output」欄）を開き、`reader` フォルダの中の `reader_trainable.safetensors` をダウンロードします。
  3. Output 全体を zip でダウンロードした場合は、zip を展開して中の `reader_trainable.safetensors` を取り出してください。

最後に PowerShell で次を実行し、4つのファイルがそろっているか確認します。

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

追加で1つだけソフトを入れます（成績の計算に使います）。

```powershell
pip install scikit-learn pandas
```

## 3. 始める前に

- **電源アダプターをつないでください。** バッテリー駆動だと大幅に遅くなります。
- **スリープの設定を確認してください。** 途中でスリープすると止まります。
  - 「設定」→「システム」→「電源とバッテリー」→「画面とスリープ」で、電源接続時のスリープを「なし」にします。
  - 終わったら元に戻してください。
- ブラウザなど、メモリを多く使うアプリは閉じておくと安心です。
- ふたを閉じるとスリープする設定の PC もあります。ふたは開けたままにしてください。

## 4. 実行する

```powershell
python pc_finetune.py --init reader_trainable.safetensors --train_csv train.csv --folds folds_prompt5.csv --out out_ft
```

**出てくる表示の流れ：**
1. `loading Qwen/Qwen3-8B-Base ...` ：モデルの読み込み（数分）
2. `starting point, 4-bit backbone: BA 0.xxxx` ：仕上げ前の成績
   - Kaggle で測った値は **0.555** です。近ければ、4bit 圧縮の影響は小さいということです。
3. `fold 0: step 10/135 loss ... eta 30 min` ：1つ目の組の仕上げ中。`eta` は残り時間の目安です。
4. `fold 0: finished ...; held-out BA 0.xxxx` ：1つ目の組の答え合わせ（540文章）の成績
5. 同じことを fold 1〜4 でくり返します。
6. `ALL DONE: {...}` が出たら完了です。

**途中で止まった場合：** 同じコマンドをもう一度実行してください。終わった組は `already done, skipped` と出て飛ばされます。

## 5. 結果を送ってください

`C:\ntl\out_ft` フォルダに、次の4つのファイルができています。

- `ft_train_lp.npz`（仕上げ後の予測）
- `base_train_lp.npz`（仕上げ前の予測）
- `report.json`（成績のまとめ）
- `log.txt`（実行の記録）

**送り方（おすすめ）：GitHub の画面から上げる**
1. https://github.com/sakayuuutu-byte/Name-That-LLM/tree/claude/compassionate-brown-rtefwa を開きます。
   - 左上のブランチ名が `claude/compassionate-brown-rtefwa` になっていることを確認してください。
2. 右上の **「Add file」→「Upload files」** を押します。
3. 4つのファイルをドラッグ＆ドロップします。
4. 下の「Commit changes」を押します。
   - 「Commit directly to the `claude/compassionate-brown-rtefwa` branch」が選ばれた状態のまま押してください。

アップロードしたら、チャットで「上げた」と教えてください。私が取り込んで評価します。

評価では、次の2点を確かめます。
- 仕上げで読み手単体がどれだけ伸びたか（仕上げ前と後の比較）
- 今のスタックに足したときに伸びるか（いつもの exp22 の検証）

`ALL DONE` の行と `report.json` の中身を、チャットに貼るだけでもまず大まかな判断はできます。

---

## 困ったとき

| 症状 | 対処 |
|---|---|
| `starting point does not match the model` | `reader_trainable.safetensors` が別のノートのものです。案B（`ntl-reader-stage1-planb`）の Output から取り直してください。 |
| `fold file does not cover train.csv` | `train.csv` が別物です。GitHub のリンクから取り直してください。 |
| `out of memory` で止まる | `--bs 2 --accum 8` を末尾に足して再実行します（一度に読む文章を減らす設定です。終わった組はそのまま残ります）。 |
| `No module named 'sklearn'` | 手順2の `pip install scikit-learn pandas` を実行してください。 |
| PC が固まる・極端に遅い | 他のアプリを閉じて再実行してください（続きから始まります）。 |
| その他のエラー | 赤い文字の最後の10〜20行をそのまま貼ってください。 |

**途中で止めたいとき：** PowerShell の画面で **Ctrl + C** を押します。続きは同じコマンドで再開できます。ただし、途中だった組は最初からやり直しになります。
