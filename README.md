# h3-fast-server

[English](README.en.md)(旧名 h3-fast-engine。2026-12-09 に改名)

MiniMax-H3 を「固定の形で全部常駐させ、1 本数秒で返す」ことだけに絞った動画生成エンジン(ワークフロー + API + MCP)。
MiniMax-H3 を 32GB に常駐させ、文章から映像 + 音声(t2va)を 352×640・7.25 秒で約 8 秒、参照画像(1 枚か複数枚。音声は任意で、無ければ音も H3 が作る)から動画(ref2va、プロンプトは呼び出し側)を 7.29 秒クリップあたり約 4 秒で作る。最初・最後のコマ(どちらか一方でも可)から動画(fl2va)は 768×448・7.25 秒で約 13 秒。t2va / fl2va は 14.37 秒を超えると前の本の最後のコマで次を続ける数珠つなぎ(合計 120 秒まで。`prompts` で本ごとの文)。画質は `quality` = fast(既定)/ high(評価回数 2 倍前後と CRF 16。768×448・7.25 秒で ref2va 9→14 秒、fl2va 13→19 秒、VRAM は同じ)。1280×704 は 7.25 秒のみで、ref2va fast 22 秒 / high 41 秒、fl2va・t2va fast 45 秒前後、ピーク 28.8GB(PyTorch の確保量 26.8GiB。確保量を 30GiB に制限した模擬で通るので 32GB 級にも入る見込み)。

使い方の注意: **参照画像・最初のコマには背景のある画を使う**。白背景の画は H3 が「背景なし」と読んで場面を作るため、
1 本(7.25 秒)を超えると 2 本目以降で構図が変わる(fl2va の最初のコマだけでも同じ)。白背景で長くするなら fl2va で最後のコマも与える。
実写・無生物・風景はアニメ人物と同じに動く(docs/design.md の検証)。形は 32 の倍数なら自由(768×448 で 12 秒、1024×576 で 24 秒、1024×768 で 35 秒、1280×704 で 43 秒)、長さは 14.37 秒まで。形 × 長さの上限は VRAM の大きさから決まる(32GB: 1280×704 は 7.25 秒まで / 48GB: 10 秒 / 64GB: 14.37 秒 / 80GB 以上: 1344×1024 の 14.37 秒まで。docs/design.md「VRAM の大きさに応じた予算」の表)。配信の標準サイズ(長辺 640 / 768 / 1024 / 1280 / 1344 × 16:9・4:3・縦)はプリセット(`/api/presets`)で選び、書き出しで配信サイズに合わせる。

![デモ GUI: t2va で 9:16 1280、本ごとの文 2 本 × 10 秒の数珠つなぎ、画質 high](docs/img/demo-gui.png)

デモ GUI(`run_demo.sh`、`http://127.0.0.1:8795/`)。左が入力(モード・画質・画角・プロンプト・長さと、モードごとの欄)、右が結果と本ごとの時間。

- 状態: **着手(2026-12-08)**。設計は [docs/design.md](docs/design.md)。
- 最初の対象 GPU: 32GB Blackwell(RTX 5090 / RTX PRO 系)。24GB 級・非 Blackwell は後。
- 出自: [Realtime_Narration_Video](https://github.com/animede/Realtime_Narration_Video) と
  [diffusers-movie-server](https://github.com/animede/diffusers-movie-server) で 2026-12 に実測した高速化
  (NVFP4、Sol-H3-VAE、先頭・末尾固定、埋め込みキャッシュ、ブロック compile)を、専用の常駐エンジンとして書き直したもの。

## インストール

### 要件

| 項目 | 内容 |
|---|---|
| GPU | Blackwell(sm_120)で VRAM 32GB 以上(RTX 5090 / RTX PRO 系)。Sol の高速エンジン(flash-attn-4 / quack)と SageAttention の wheel が sm_120 専用で、他の GPU は未対応。実測(96GB 機): 起動ピーク 21.2GiB、768 級の生成 20〜25GiB、1280×704 の生成 26.8GiB(いずれも PyTorch の確保量。nvidia-smi はこれに確保器のキャッシュ 3〜6GiB と確保器の外 1GiB が乗るが、キャッシュは上限で自動的に返る)。`H3FAST_VRAM_CAP_GIB=30` で 32GB 級を模擬して起動・768・1280 が通ることを確認。32GB の実機は未確認。48GB 以上では形 × 長さの上限が自動で広がる(1344×1024 の 14.37 秒は 76.6GB) |
| ドライバ / CUDA | torch 2.9.0+cu128 が動くドライバ(確認環境: RTX PRO 6000、driver 580、CUDA 12.8 wheel) |
| OS / Python | Linux、Python 3.12(venv) |
| ホスト RAM | 64GB 以上(pinned で約 36GiB 常駐: TE 13 + transformer_ref 13 + VAE 5 + Sol の参照本体)。初回のキャッシュ作成は空き 45GB 以上。128GB 推奨 |
| ディスク | 常用: Sol-H3-VAE 6GB、lightx2v LoRA 6.5GB、MiniMax-H3 の小物、量子化キャッシュ 3 つ 42GB。初回のキャッシュ作成だけ: 元の重み(MiniMax-H3 の text_encoder 66GB、MiniMax-H3-Pruned 38GB、Kijai 12.5GB)。`all` を通すと元が全部残るので合計約 160GB、`--delete-source` なら段ごとに消してピーク 83GB |
| ツール | ffmpeg / ffprobe(libx264)。任意: AivisSpeech(ref2va の文章読み上げ、`TTS_URL` 既定 `http://127.0.0.1:10101`) |

GPU は専有が前提(TTS・LLM・デスクトップ描画の同居は不可)。

### 1. venv と依存

```bash
cd h3-fast-server
python3.12 -m venv venv && venv/bin/pip install --upgrade pip
venv/bin/pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install "git+https://github.com/huggingface/diffusers.git@d5baa4fb548294f47dbca49890abd4b291204c60"
venv/bin/pip install <sageattention-2.2.0-cp312-cp312-linux_x86_64.whl>
venv/bin/pip install comfy-kitchen==0.2.37 --no-deps
venv/bin/pip install -r requirements.txt --pre
```

diffusers・SageAttention・comfy-kitchen(依存を引かない)は先に入れる(`requirements.txt` の版指定はその後の確認用)。

- diffusers はモジュラー MiniMax-H3 を含む開発版をコミット固定で入れる(`requirements.txt` の `diffusers==0.40.0.dev0` はその版の表示用。PyPI には無い)。
- `--pre` は Sol の `flash-attn-4` / `quack-kernels` / `nvidia-cutlass-dsl`(ベータ版)のため。
- SageAttention 2.2.0 は sm_120 向けの自前ビルドが要る。[diffusers-movie-server](https://github.com/animede/diffusers-movie-server) の
  `backends/minimax-h3/third_party/wheels/` のビルド済み wheel を入れるか、`VENV_REBUILD.md` の手順でビルドする(`MAX_JOBS=4` でホスト RAM を守る)。
  無い場合は `h3fast/config.py` の `Profile.attn_backend` を `"native"`(SDPA)にする(未計測、遅くなる)。
- torchao は 0.17.0 固定(量子化キャッシュの形式がこの版)。torch を 2.11 系に上げない(torchao / SageAttention が壊れる)。

### 2. モデル(初回起動で HF から自動取得)

| 取得元 | 用途 |
|---|---|
| `MiniMaxAI/MiniMax-H3` | vae / audio_vae / scheduler / tokenizer / processor(text_encoder 32B は量子化キャッシュから読むので本体は使わない) |
| `multimodalart/MiniMax-H3-Pruned` | transformer の remote code と config(重みは量子化キャッシュ側。初回のキャッシュ作成時だけ bf16 38GB を使う) |
| `Efficient-Large-Model/Sol-H3-VAE` | 高速デコーダ(`code/` と重み) |
| `lightx2v/Minimax-h3-Turbo` | 蒸留 LoRA(ref2va: 8step v1.0 既定 / 8step v1.1・4step v1.0 は選択肢、t2va・fl2va: fl2v 4step v1.0。起動時に自動取得) |

モデルと重みはこのリポジトリでは再配布しない。必要なら `huggingface-cli login` を先に。

### 3. 量子化キャッシュ(初回だけ、`scripts/setup_caches.py`)

エンジンは次の 3 つを `H3FAST_PREQUANT_DIR`(既定 `~/diffusers-movie-server/backends/minimax-h3/models/prequant`。別の場所なら環境変数で指す)から読む。
無ければ起動時に「初回は setup で作る」のエラーで止まる。作るのは同梱の `scripts/setup_caches.py`(diffusers-movie-server は不要):

```bash
venv/bin/python scripts/setup_caches.py check
```

```bash
H3FAST_PREQUANT_DIR=$PWD/models/prequant venv/bin/python scripts/setup_caches.py all
```

| ディレクトリ | 中身 | 作り方(スクリプトが行う) | 要件 / 時間 |
|---|---|---|---|
| `te_bnb-4bit_prune1`(17GB) | MiniMax-H3 の text_encoder(Qwen3-VL-32B)を bnb NF4 に量子化し、H3 が読む層より上(51〜63 層と lm_head)を落とす | `MiniMaxAI/MiniMax-H3` の text_encoder(bf16 66GB、無ければ DL)を 51 層の設定で 4bit 読み込み → `save_pretrained` | GPU 約 18GB、約 40 秒 |
| `transformer_ref_pruned_ck_nvfp4`(12.5GB) | AdaLN-pruned の transformer_ref を comfy-kitchen NVFP4(QKV は W4A8)に | `multimodalart/MiniMax-H3-Pruned` の transformer_ref(bf16 38GB、無ければ DL)を CPU に置き、層ごとに GPU で量子化 | 空きホスト RAM 45GB 以上、約 35 秒 |
| `transformer_base_pruned_ck_w4a8`(12.5GB) | Kijai の W4A8 配布物を本プロジェクトの形式に変換 | `Kijai/MiniMax-H3-experimental` の `minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`(12.5GB、無ければ DL。手元にあれば `--kijai-file`)を変換 | GPU 不要、約 2 分(DL 込み) |

GPU 1 枚を単独で使うので、デモは止めてから実行する。出来上がりは diffusers-movie-server が作るものとテンソル単位でビット一致する(2026-12-09 に 3 つとも確認)。

ディスク: 元の重みは消さないので、`all` を通すと元 66 + 38 + 12.5GB と出来上がり 42GB の合計(約 160GB)が要る。`--delete-source` を付けると
各段の完了後に元を消す(te: text_encoder のシャードだけ、ref: transformer_ref の bf16 シャードだけ、base: Kijai のリポジトリ全体。config や remote code など
エンジンが起動時に読む小物は残す)ので、ピークは te の段の 66 + 17 = 83GB になる:

```bash
H3FAST_PREQUANT_DIR=$PWD/models/prequant venv/bin/python scripts/setup_caches.py all --delete-source
```

### 4. 起動

```bash
H3FAST_PYTHON=$PWD/venv/bin/python bash run_demo.sh
```

GUI は `http://127.0.0.1:8795/`、API は同じポートの `/api/jobs`(`h3fast/api.py` の docstring が仕様)。起動は常駐の読み込みと 352×640 / 640×352 の Sol 暖機で
2〜3 分。初めて使う形は Sol の自動調整に 40〜90 秒かかるので、使う画角を先に通しておくと速い:

```bash
venv/bin/python scripts/prewarm_presets.py --only 16:9-768,9:16-768
```

| 環境変数 | 既定 | 意味 |
|---|---|---|
| `H3FAST_PYTHON` | movie-server の venv | 使う Python |
| `H3FAST_BACKEND` | `native` | `native` = 常駐エンジン / `gateway` = movie-server 経由 |
| `H3FAST_PREQUANT_DIR` | movie-server の `models/prequant` | 量子化キャッシュの置き場 |
| `H3FAST_PROFILE` | `32gb-blackwell` | 既定の形(352×640)。`32gb-blackwell-landscape` は 640×352 |
| `H3FAST_LORA_REF` | `8step` | ref2va の蒸留 LoRA(`4step` / `8step` = 8step v1.0 / `8step-v1.1`。v1.1 はアニメ調で暗転することがある) |
| `HOST` / `PORT` | `127.0.0.1` / `8795` | 待ち受け |
| `TTS_URL` / `TTS_SPEAKER_ID` | `http://127.0.0.1:10101` / `888753760` | AivisSpeech(ref2va の文章読み上げ) |
| `CUDA_VISIBLE_DEVICES` | — | 複数 GPU のときは 1 枚に絞る |
| `H3FAST_VRAM_CAP_GIB` | — | PyTorch の確保量の上限(GiB)。大きい GPU で小さい GPU を模擬するとき(例 30 で 32GB 級) |
| `H3FAST_VRAM_GIB` | GPU 0 の容量 | 予算を決める VRAM(GiB)。形 × 長さの上限はこれから計算する(docs/design.md の表) |
| `H3FAST_MAX_TOKENS` | VRAM から | 1 クリップの潜在トークンの上限を直接指定(幅/16 × 高さ/16 × T) |
| `H3FAST_AUTOTUNE_CLONES` | `1` | 初めての形で走る quack の自動調整が持つ入力の複製の組数。1 で初回のピークが定常と同じになる。0 は quack の既定(4 組、+50KB/トークン) |
| `H3FAST_SHAPES_FILE` | `~/.cache/h3fast/sol_shapes.json` | この機械で一度組んだ Sol の形の記録(初回構築の予算を当てるかどうか) |

### 5. 動作確認

```bash
curl -s http://127.0.0.1:8795/api/presets | head -c 300
```

```bash
curl -s -X POST http://127.0.0.1:8795/api/jobs -F mode=t2va -F canvas=640x352 -F seconds=5 --form-string "prompt=A small orange cat walks along a sunlit garden path, birds chirping."
```

返った `id` で `GET /api/jobs/<id>` が `"status": "done"` になれば `GET /api/jobs/<id>/video` が mp4(640×352 の 5 秒で約 7 秒)。出力は `data/<id>/result.mp4`。

## ライセンスとクレジット

このリポジトリのコードは Apache License 2.0(`LICENSE`、`NOTICE`)。著作権は YUZUKI (animede)。各ソースファイルの先頭に表記がある。

**クレジット表記のお願い**: このエンジンやその派生物を使った成果物・サービス・記事・論文などで、可能な範囲で
「h3-fast-server by YUZUKI (animede) — https://github.com/animede/h3-fast-server」のような表記をしていただけると助かります。
これは任意のお願いで、Apache License 2.0 が与える権利を制限したり条件を加えたりするものではありません(`NOTICE` の商用利用の連絡のお願いも同じ)。

モデル・重み・外部ライブラリはこのリポジトリでは再配布せず、それぞれの条件に従います(初回起動と setup で取得する):

| 名前 | 用途 |
|---|---|
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 本体(text_encoder / VAE / audio VAE / scheduler) |
| [multimodalart/MiniMax-H3-Pruned](https://huggingface.co/multimodalart/MiniMax-H3-Pruned) | AdaLN-pruned の transformer(remote code と bf16) |
| [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | base(t2va / fl2va)の W4A8 量子化済み重み |
| [Efficient-Large-Model/Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) | 高速デコーダ |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 蒸留 LoRA(4 / 8 step) |
| [diffusers](https://github.com/huggingface/diffusers)(モジュラー MiniMax-H3) | パイプライン |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)、[SageAttention](https://github.com/thu-ml/SageAttention)、[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)、[torchao](https://github.com/pytorch/ao) | 量子化カーネル・注意 |

`h3fast/` の多くは同じ作者の [diffusers-movie-server](https://github.com/animede/diffusers-movie-server)(Apache-2.0)からの移植で、各ファイルの docstring に移植元を記す。
