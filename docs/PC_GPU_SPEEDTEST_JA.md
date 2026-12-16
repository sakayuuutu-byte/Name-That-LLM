# 自分の PC の GPU で「読み手」の学習速度を測る手順書

**対象：** NVIDIA GeForce RTX 4060 Laptop GPU（専用メモリ 8GB）を積んだ Windows のノート PC

**目的：** Kaggle で学習している読み手（Qwen3-8B を24層に切ったもの）が、この PC で1周（62,976文章）を何時間で学習できるかを実測すること。8GB に収めるため、モデルは4bitに圧縮して載せます。

**かかる時間：** 準備に30分〜1時間（大半はダウンロード）、テスト本体は各5〜10分です。

> コマンドはすべて **PowerShell** に1行ずつ貼り付けて Enter を押します。
> 灰色の枠の中だけをコピーしてください。行頭に `PS C:\...>` のような表示は要りません。

---

## 0. 事前チェック

- **ディスクの空き容量が 30GB 以上あること。**
  - 内訳：8Bモデル約16GB ＋ 小さいモデル約3.5GB ＋ ソフト類約6GB。
  - 確認方法：エクスプローラーで「PC」を開くと、C ドライブの空き容量が出ます。
- **電源アダプターをつなぐこと。** ノート PC はバッテリー駆動だと GPU の速度が大きく落ちます。
- テスト中は **ブラウザなど他のアプリをなるべく閉じてください。** スクショの時点で PC のメモリが 13.4/15.7GB 使われていました。8B モデルを読み込む際に PC のメモリも使います。

## 1. Python を入れる（入っていれば飛ばしてよい）

1. https://www.python.org/downloads/ から **Python 3.12** の Windows 版インストーラーをダウンロードします。
   - 3.13 でも動く見込みですが、3.12 が無難です。
2. インストーラーの最初の画面で、**「Add python.exe to PATH」にチェックを入れて** 「Install Now」を押します。
3. スタートメニューで「PowerShell」と入力して開き、次を実行します。

```powershell
py -3.12 --version
```

`Python 3.12.x` と出れば OK です。

> **すでに別のバージョンが入っている場合：** `py --list` で入っているバージョンを確認できます。3.10〜3.14 ならどれでも使えます。以下の `py -3.12` を、そのバージョン（例：`py -3.14`）に読み替えてください。

## 2. 作業フォルダと専用の環境を作る

他のソフトと混ざらないよう、作業専用のフォルダと「仮想環境」（このテスト専用の Python の部屋）を作ります。

```powershell
mkdir C:\ntl
```

```powershell
cd C:\ntl
```

```powershell
py -3.12 -m venv venv
```

```powershell
.\venv\Scripts\Activate.ps1
```

行頭に `(venv)` と付けば成功です。

**「スクリプトの実行が無効」という赤いエラーが出た場合：** 次を1回だけ実行してから、もう一度 `.\venv\Scripts\Activate.ps1` を実行してください。

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

> PowerShell を閉じて後日続きをやるときは、`cd C:\ntl` と `.\venv\Scripts\Activate.ps1` だけ実行し直せば元の状態に戻ります。

## 3. 必要なソフトを入れる

まず、GPU 対応版の PyTorch を入れます（約3GB）。

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

GPU が見えているか確認します。

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`True NVIDIA GeForce RTX 4060 Laptop GPU` と出れば OK です。`False` の場合は、末尾の「困ったとき」を見てください。

`No matching distribution` と出る場合は、その Python のバージョンに PyTorch がまだ対応していません。`deactivate` を実行し、`Remove-Item -Recurse -Force venv` で環境を消してから、別のバージョン（例：`py -3.10`）で手順2から作り直してください。

続けて、残りのソフトを入れます。

```powershell
pip install transformers accelerate bitsandbytes safetensors huggingface_hub
```

## 4. テスト用スクリプトを置く

1. ブラウザで次の URL を開きます（GitHub にログインした状態で開いてください）。
   https://github.com/sakayuuutu-byte/Name-That-LLM/blob/claude/compassionate-brown-rtefwa/reader/pc_speedtest.py
2. 画面右上の **ダウンロードボタン**（下向き矢印、「Download raw file」）を押します。
3. ダウンロードした `pc_speedtest.py` を **C:\ntl** に移します。

## 5. テスト①：小さいモデルで動作確認（約5分＋ダウンロード約3.5GB）

まず小さいモデル（Qwen3-1.7B）で、仕組みが動くかを確認します。モデルは初回だけ自動でダウンロードされます（Hugging Face から。ログインは不要です）。

```powershell
python pc_speedtest.py --model Qwen/Qwen3-1.7B-Base
```

最後に `RESULT` で始まる行が3行出れば成功です。

- 途中に `UNEXPECTED` と書かれた表が出ますが、**正常です**。使わない後ろの層を読み飛ばしたという意味です。
- 黄色い警告（Warning）も無視して大丈夫です。

## 6. テスト②：本番のモデル（8B、4bit 圧縮）（約10分＋ダウンロード約16GB）

```powershell
python pc_speedtest.py --model Qwen/Qwen3-8B-Base
```

- ダウンロードに時間がかかります。回線によっては30分以上かかることもあります。
- メモリ不足になると、スクリプトが自動でバッチサイズ（一度に読む文章の数）を 4 → 2 → 1 と下げて再挑戦します。

## 7. 結果を送ってください

テスト①と②それぞれについて、最後に出る `RESULT` の3行を、コピーで貼るかスクショで送ってください。例：

```
RESULT model=Qwen/Qwen3-8B-Base keep=24 max_len=384 4bit=True batch=4
RESULT 0.500 s per passage -> one epoch (62976 passages) about 8.7 h
RESULT peak GPU memory 6.80 GB
```

**読み方：**
- 2行目の「about ○ h」が、1周の学習にかかる時間の見積もりです。
  - Kaggle（T4 × 2枚）では 3.6 時間です。
  - 入力はすべて最大の長さで測っているため、実際はこれより少し速くなります。
- 3行目は、GPU のメモリを最大でどれだけ使ったかです。8GB に対してどれだけ余裕があるかが分かります。

---

## 困ったとき

| 症状 | 対処 |
|---|---|
| `torch.cuda.is_available()` が `False` | 手順3の `pip install torch --index-url ...` をやり直します。先に `pip uninstall torch` を実行してからにしてください。それでもダメなら、NVIDIA の公式サイトから GPU ドライバーを更新します。 |
| `No CUDA GPU visible to PyTorch` で止まる | 上と同じです。 |
| `bitsandbytes` 関係のエラー | `pip install -U bitsandbytes` を実行してから再実行します。だめならエラー文の最後の10行ほどを送ってください。 |
| `Out of GPU memory even with batch size 1` | `python pc_speedtest.py --model Qwen/Qwen3-8B-Base --max_len 256` を試します。 |
| PC が固まる・極端に遅い | PC 本体のメモリ不足です。他のアプリを全部閉じてから再実行してください。 |
| ダウンロードが途中で止まる | 同じコマンドをもう一度実行すれば続きから再開します。 |
| その他のエラー | 赤い文字の最後の10〜20行をそのまま貼ってください。 |

## あとかたづけ（不要になったら）

- 作業フォルダ：`C:\ntl` を削除します。
- ダウンロードしたモデル（合計約20GB）：`C:\Users\<ユーザー名>\.cache\huggingface` にあります。不要になったらフォルダごと削除してください。
  - 本番の学習をこの PC でやる場合は、再ダウンロードを避けるため残しておいてください。
