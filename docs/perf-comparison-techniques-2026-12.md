# 高速化の手法の比較: diffusers-movie-server の H3 / h3-creator-studio / h3-fast-engine(2026-12-09)

パフォーマンス比較の 1 回目。まず「何で速くしているか」を並べる。実測の比較(同じ機械・同じ入力)は次の段で行う。
出どころ: movie-server `backends/minimax-h3/README.md`・`core/profile.py`・`gateway/backends.py`、creator-studio `studio/components.py`・
`README.md`、r-n-v `docs/h3-techniques-portability-2026-12.md`・`docs/h3-speedup-history-2026-12.md`、本リポジトリ `docs/design.md`。

## 1. 三者の位置づけ

| | diffusers-movie-server の H3 | h3-creator-studio | h3-fast-engine |
|---|---|---|---|
| 役割 | 汎用バックエンド(t2va / fl2va / ref2va / t2i / ref2i、バッチ、LLM 整形)。VRAM 級 8〜96GB の分岐を持つ | 制作アプリ。**H3 の生成は movie-server のバックエンドそのもの**(`components/minimax-h3`、port 8611)を子プロセスで動かす | 専用エンジン。常駐・固定の形・1 本数秒に絞る。movie-server から部品を移植し、段取りを削った |
| H3 の構成の決め方 | `H3_PROFILE`(auto = 総 VRAM で級を選ぶ)か gateway のプリセット(`realtime-ref2va-lx4-32gb` 等 30 種) | VRAM の**利用枠**から級を選ぶ(`h3_profile`: 利用枠以下の最大の級)。share モードの既定枠は総 VRAM の 1/2(上限 48GiB)なので、**96GB 機でも 32gb 級**、40〜48GB 機は 16gb 級。ライト版は `H3_PROFILE=lite` | プロファイル固定(`32gb-blackwell`)。環境変数の上書きは LoRA(`H3FAST_LORA_REF`)など少数 |
| 対象 GPU | 6GB〜96GB、Windows / Linux、非 Blackwell 含む | 同上(入門機が主眼: 8〜16GB) | **32GB Blackwell 以上**(NVFP4、Sol の FlashAttention-4、sage attention sm_120) |

creator-studio は H3 を自分で速くしているのではなく、**movie-server の級(TIERS)の既定 + 少数の環境変数**で動かしている。
したがって「creator-studio の高速化」= movie-server の 32gb / 16gb / 8gb / lite 級の手法。

## 2. 手法ごとの有無

○ = 使う、△ = 条件つき / 選択肢、× = 使わない。creator-studio 列は 96GB 機で share モードのときの実効構成(32gb 級)を基準に、
8〜16GB 級(16gb / 8gb / lite)の違いを括弧で示す。

| 手法 | movie-server(gateway `realtime-ref2va-lx4-32gb` など実時間プリセット) | creator-studio(32gb 級 / 入門機) | h3-fast-engine |
|---|---|---|---|
| transformer の量子化 | int8 / ck-w4a8 / NVFP4(Q/K/V は W4A8)/ fp8 / nf4 から選ぶ。実時間プリセットは NVFP4 | 32gb 級: **int8 をブロック単位で GPU へ流す**(`H3_LOWVRAM=group`、常駐しない)。lite: Kijai の pruned ck-w4a8 | **NVFP4 常駐**(ref)、ck-w4a8 常駐(base)。量子化キャッシュから読む |
| AdaLN-pruned transformer_ref(50 層) | △(`H3_PRUNED=1`、実時間・pruned 系プリセット) | ×(級の既定には無い。lite のみ pruned ck-w4a8) | ○(ref・base とも pruned) |
| transformer の常駐(再ロード無し) | △(`H3_KEEP_TRANSFORMER` / `H3_KEEP_REF2VA`、48GB 以上) | ×(group = 毎回ブロックを流す。exclusive モードでは生成のたびにエンジンを載せ替え) | ○(ref と base を両方持ち、使わない方は pinned host へ退避 0.4s) |
| ブロック compile + LoRA 融合 + 足し込みの新テンソル化 | ○(`H3_BLOCK_COMPILE` / `H3_PRUNED_COMPILE=3` / `H3_LORA_FUSE=2` / `H3_LORA_COMPILE_OOP`) | ×(級の既定には無い) | ○ |
| attention | sage(sm_120)/ SDPA | sage(Linux・sm_120 のときだけ。他は SDPA) | sage 固定 |
| 蒸留 LoRA と評価回数 | lightx2v 4 / 8 step、Pika、Turbo-Fusion を選べる。実時間プリセットは 4 step 用を 3 step(評価 2 回) | **lightx2v 4 step 用を 4 step**(評価 3 回。`_TURBO`、32gb 級以下は起動時に固定) | **8 step 用 v1.1 を 3 step(評価 2 回)**。4 step 用は選択肢 |
| FirstBlockCache | △(`H3_CACHE=fbc`、int8+SDPA では不発の実測) | △(既定 fbc だが turbo との併用効果は未確認) | ×(短尺・評価 2 回では効かない) |
| テキストエンコーダ | 32B bnb-4bit。`H3_TE_PRUNE`(51 層、ビット一致)、`H3_TE_STREAM`(LM 層をピン留めホストから窓付きで流す)、`H3_TE_DIET`、投影 TE(4B + 線形写像、近似) | 32gb 級: 32B bnb-4bit + TE_PRUNE(常駐 ~17GB)。16gb / 8gb / lite: **投影 TE(4B)** + STREAM / DIET | 32B bnb-4bit・51 層・LM 層を窓付きストリーム(残留 ~1GB)。vision tower の patch_embed を Linear 化(7.5s → 0.1ms) |
| 参照 prefix の KV キャッシュ | ○(`H3_REF_PREFIX_CACHE_SINGLE`、pruned 系プリセット) | ×(級の既定には無い) | ○(1 件、CPU へ退避) |
| プロンプト埋め込みキャッシュ | ○(`H3_PROMPT_EMBEDS_CACHE`) | × | ○ |
| 参照潜在のキャッシュ(画素 md5) | × | × | ○ |
| 映像デコード | light VAE / Sol 参照エンジン / **Sol 高速エンジン**(Blackwell、形ごとに実行体、固定長)/ fp16 VAE | **fp16 VAE**(`H3_VIDEO_VAE_FP16`、32GB 以下の級)。Sol は使わない | **Sol 高速エンジン**(形ごとに実行体 1 つ常駐、uint8 出力、重みは bf16 本体と共有、fp32 本体は CPU) |
| デコードとデノイズの時間分割(VRAM) | △(プリセットによる) | × | ○(`vram_timeshare`: デノイズ中は Sol の作業域を解放、デコード中は transformer を退避) |
| 書き出し | ffmpeg(x264) | ffmpeg | ffmpeg x264 veryfast・CRF 16、生のコマをパイプ、配信サイズへの拡縮は同じ符号化で |
| 先頭・末尾の固定(端点) | ○(ref2va、first/last_frame) | ×(MV のシーンは独立に作って結合) | △(任意 `pins`。末尾固定の符号化は 5 コマに短縮) |
| 音声行の固定(vocal_lock) | ○(既定 ON) | ○(既定 ON、MV のリップシンク) | △(任意、既定 OFF) |
| 参照画像の短辺 | 既定 2048(`H3_REF_IMAGE_SHORT_EDGE`) | 14GiB 未満は 768、Windows は 1024、Linux は 2048 | 768(Profile) |
| 1 本の長さ | 5〜15 秒 | シーン 5〜10 秒 | 2.3〜14.37 秒(長さの級 52 / 72 / 102 潜在で Sol の固定長を選ぶ。既定 7.25) |
| GPU を複数エンジンで共有 | gateway が載せ替え | **share モード**: H3 / H3-Image / ACE を枠で同居、exclusive は 1 つずつ載せ替え | 単独占有 |

## 2b. movie-server の通常モード(VRAM の級で 3 方式)

movie-server の H3 は `H3_LOWVRAM` で「大きい重みをどう置くか」が 3 方式に分かれ、creator-studio が選ぶ級(TIERS)もこのどれかに落ちる。
数字は `docs/FEATURES.md` の実測(主に t2va 768²・5 秒、30 step、turbo なし。ref2va は 768×448・8 秒・turbo 4 step)。

| 方式 | 級 / gateway プリセット | 重みの置き方 | 固定費(1 リクエストごと) | 実測 |
|---|---|---|---|---|
| **全常駐**(`H3_LOWVRAM=0`) | 96gb(bf16)、96gb-int8、80gb(int8) | TE nf4 21GB + transformer(bf16 66GB / int8 34GB)+ VAE 11GB を GPU に置く | bf16 は transformer_ref と TE が同時に載らず、ref2va のたびに transformer_ref を載せ替える(34.7s)。int8 なら載せ替え無し | t2va 768² 5 秒: 約 160s(peak 92GB)。ref2va 768×448 8 秒 turbo: bf16 168.4s / **int8 92.7s**(denoise 20.9s、decode 5.5s、固定費 66.3s = 参照の符号化 ~55s + VAE の往復 11.6s) |
| **フェーズ循環**(`H3_LOWVRAM=1`) | 48gb、48gb-lowvram、48gb-hyperflow | TE と transformer を同時に置かない。TE ロード → 符号化 → TE 解放 → transformer(int8)ロード → デノイズ → 解放 → VAE → デコード。リクエスト間は何も常駐しない | 毎回 TE と transformer のロード・解放(ページキャッシュ温で 10〜26s + 16s) | t2va 768² 5 秒: 約 215s(peak 38.9GB)。固定費を削った到達点(turbo 4 step + TE を 2 枚目 GPU + `H3_KEEP_TRANSFORMER`): t2va **44.2s**、t2i 9.7s(素の 351s / 157s から 8 倍 / 16 倍) |
| **ブロック流し**(`H3_LOWVRAM=group`) | 32gb、16gb、8gb(creator-studio の 96GB share モード・40〜48GB 機・入門機はすべてこれ) | transformer int8 の 50 ブロック(30.1GiB)をピン留めホストに置き、各 step で窓 2 ブロックずつ GPU へ流す(自作ストリーマ `H3_GROUP_STREAM=own`)。TE は常駐(16gb 以下は投影 TE) | 転送が律速。ロード時にピン留め 15s。step 数に比例するので turbo 4 step が効く | t2va 768² 5 秒: 約 280s(30 step、peak 28.7GB)。A4000 16GB: 30 step 790s → **4 step 151s**。8GB 級の指定: 768² 209s・3.08GB |

補足:

- 「律速はデノイズではなく load/free の固定費」が movie-server の中心的な発見で、全常駐 + int8(96gb-int8)でも ref2va の 92.7s のうち
  66.3s が固定費(参照の符号化 55s は TE の vision tower。h3-fast-engine ではこれが 0.4s + prefix KV キャッシュ)。
- 常駐系の上位プリセット(`96gb-pruned-resident`、`48gb-pruned-lowvram`、`realtime-ref2va-*`、`ref2va-only-32gb`)は、この 3 方式の上に
  pruned + 量子化キャッシュ + 全常駐 + prefix KV + TE stream を重ねたもので、h3-fast-engine はその終点(`realtime-ref2va-lx4-32gb` 相当)を
  専用に書き直したもの。
- 同じ機械でも、方式が違えば同一 seed の画は変わる(int8 / 投影 TE / SDPA は軌道の分岐。FEATURES.md「速度の正直な注記」)。
  比較は目視で行う。

## 3. 速さに効いている順(movie-server の実測、r-n-v docs/h3-speedup-history §3)

PRO 6000・352×640・7.29 秒の連続生成で、cadence 約 4.2s(実時間比 0.58)。内訳で効いた順:

1. **常駐**(load/free の固定費をゼロに)。movie-server の 48GB 級では「律速はデノイズでなくモデルの load/free」だった
2. **蒸留 LoRA を少ない評価回数で**(評価 2 回。denoise −36%)
3. **NVFP4**(W4A8 比 denoise −12%)、**ブロック compile + LoRA 融合**(−12% と −5.6%)
4. **Sol 高速エンジン**(デコード 2.5 → 0.9s)
5. 埋め込み・prefix・参照潜在のキャッシュ(1 本 −1s 級)、TE patch_embed の Linear 化(新しい参照の初回 −7s)、末尾固定の短縮(−2.3s)

creator-studio の実効構成(32gb 級 = group offload + fp16 VAE + 4 step 用 LoRA 4 step、常駐なし)はこの 1・3・4 を持たない。
README の実測(MV「星降る夜に歌う」、横長 768×448・5〜6.5 秒のシーン): PRO 6000 で 1 シーン 1 分 12〜33 秒、RTX 4060 8GB で 3.6〜5.4 分。
同じ機械・近い形(h3-fast-engine 768×448 7.25 秒)は 1 本 12 秒前後(design.md)なので、**同一機で 5〜8 倍の差**が見込まれるが、
入力・長さ・LoRA が違うので次の段で揃えて測る。

## 4. 次の段(実測)で揃えること

- 同じ機械(GPU0 = RTX PRO 6000)、同じ参照画像・音声・プロンプト(公式形式)・seed、同じ形(768×448 または 640×480)と長さ(7.25 秒)
- 測るもの: 1 本の壁時計(投入 → mp4)、内訳(符号化 / denoise / decode / mux)、ピーク VRAM、同一 seed の画の差(目視 + 相関)
- creator-studio は実際の起動構成(share モード → 32gb 級)と、同じ movie-server を 96gb 級 / 実時間プリセットで動かした場合の両方を測る
  (アプリの構成の選び方による損と、バックエンドの手法による差を分ける)

プリセットの選び方(3 軸の早見表)は movie-server 側の `docs/h3-preset-guide-20261209.md`。

## 5. 実測(2026-12-09 夜、同一機・同一入力)

条件: RTX PRO 6000 Blackwell 96GB 1 枚(`CUDA_VISIBLE_DEVICES=0`)、ref2va、768×448、音声 6.86 秒 → 175 コマ(7.29 秒)、seed 1004、
公式 6 セクションの同じプロンプト、参照は 1024² の全身画 1 枚。各構成でサーバを立て直し、3 本投げて 2 本目以降を定常値とした
(1 本目は初回ロード・autotune・Sol の組み立てを含む)。movie-server は `/api/ref2va`、h3-fast-engine は `/api/jobs`(clip_seconds 7.25、pins なし)。
時間は各サーバが返す `total_elapsed_s`(壁時計との差は 0.5 秒以内)。

| 構成 | 起動の指定 | step(評価回数) | 参照の短辺 | 合計(定常) | denoise | decode | 残り(固定費) | peak VRAM | 1 本目 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| A: movie-server 32gb 級(= creator-studio の 96GB 機の既定) | `H3_PROFILE=32gb`(group offload、int8、turbo) | 4(3) | 2048 | **54.0s** | 21.1s | 4.7s | 28.2s | 23.2GB | 76.9s |
| B: movie-server 96gb-int8(全常駐) | `H3_TRANSFORMER_QUANT=int8` | 4(3) | 2048 | **34.8s** | 18.5s | 4.5s | 11.8s | 75.0GB | 76.0s |
| C: movie-server realtime-ref2va-lx4-32gb(NVFP4 + Sol) | プリセットの env 一式(`H3_SOL_PREWARM=52x48x28`) | 3(2) | 768 | **10.2s** | 4.7s | 4.2s | 1.3s | 30.1GB | 49.6s |
| C': 同上、参照の短辺 2048 | 同上 | 3(2) | 2048 | 13.4s | 7.4s | 4.2s | 1.8s | 31.4GB | 20.0s |
| D: h3-fast-engine(既定: 8step LoRA、評価 2 回) | `run_demo.sh` | 3(2) | 768 | **7.2s** | 5.2s | 1.0s(+mux 0.8s) | 0.3s | 22.5GB | 10.8s |

- A と B は turbo LoRA 4 step(movie-server の run.sh の既定は 8step v1.0 のファイルを 4 step で使う)。C は 4step v1.0 を 0.05、D は 8step v1.1 を 0.0625。
  A/B を 3 step にすれば denoise は 2/3 になるが、固定費は変わらない。
- **倍率**: D は A の 7.5 倍、B の 4.8 倍、C の 1.4 倍。A→B(全常駐)で固定費 28s → 12s、B→C(pruned NVFP4 + prefix KV + TE stream + Sol)で
  固定費 12s → 1.3s と denoise 18.5s → 4.7s、C→D で decode 4.2s → 1.0s と固定費 1.3s → 0.3s。
- **A の固定費 28s の中身**: 参照の符号化(TE の vision tower、A/B は短辺 2048)+ ブロック転送の準備 + VAE の GPU⇔CPU 往復。
  creator-studio はこの構成で 1 場面 1 分前後(README の MV 実測)と整合する。
- **denoise は C が D より 10% 速い**(4.7s 対 5.2s)。C は `H3_BLOCK_COMPILE=1`(50 ブロックの torch.compile)と `H3_LORA_FUSE=2` を持ち、D はこれを持たない。
  D の残りの差は Sol の fast エンジン(decode 1.0s)と、符号化・準備のキャッシュ(text_encode 0.01s、prepare 0.1s)。
- **C' の参照 2048 は denoise +2.7s**(参照トークンが 7 倍)。creator-studio は Linux で 2048 を既定にしているので、A/B の数字はこの重い側。
- 1 本目: A/B は transformer_ref のロードと参照の符号化、C は Sol の組み立てと compile、D は Sol の組み立て 1.6s + TE 1.1s + 準備 1.0s。

### 画(同じ seed・同じ参照)

A・B・C は全身が白背景に立つ構図を 175 コマ保った。C' だけ参照の正方形領域の左右に背景のぼかしが足された(軌道差)。

**D は最初 5 本すべてが後半で顔アップへ流れた**(step 3/4/5、vocal_lock の有無、LoRA 4step/8step のどれでも)。原因は movie-server との差分を
追って判明: h3-fast-engine は参照をキャンバスの縦横比に中央で切ってから渡していた(r-n-v 由来の `crop_to_aspect`、1024² → 1024×597)。
16:9 に切ると頭と足が落ち、モデルは欠けた顔を補って顔アップへ流れる。movie-server は切らずに渡す(短辺だけ揃える)。
切り出しを任意指定(`ref_crop`、既定 off)に変えると D も 4/4 本で全身を保った。これまでの ref2va の検証(§design.md 2026-12-09 夜)は
640×480 で、1024² を 4:3 に切っても全身が残っていたため気づかなかった。**参照の構図を保つなら切らない**が正しい既定。

### 次

- D に `H3_BLOCK_COMPILE` 相当(ブロックの torch.compile)と LoRA の融合を入れれば denoise は C に並ぶ見込み(-10%)。
- creator-studio 側: 同じ機械で realtime-ref2va-lx4 系のプリセットを使えば 1 場面 54s → 10s。creator-studio の `h3_profile` が 96GB 機で 32gb 級を選ぶ
  設計(share 予算 = 総量/2)をどう変えるかは別件。

## 6. 評価回数の数え方の再評価(2026-12-09 夜、同一入力・seed 1004・参照は切らない)

r-n-v の開発ノート 15.20 の指摘(diffusers 版 H3 の `num_inference_steps=N` は評価 N−1 回。全アプリの「4 step」は評価 3 回、
8 step 用 LoRA を学習どおり 8 回評価したことは無い)を、§5 の構成で step 数を振って見直した。時間は定常値、画は同 seed のコマ並べと
顔の拡大(`data/bench-20261209/sheet-E-*.png`)、「コマ間差」はグレー 192×112 に縮めた連続コマの平均絶対差(動きとちらつきの合計。
小さいほど静止に近い)。

| 構成 | LoRA | step(評価) | 合計 | denoise | 1 評価あたり | コマ間差 | 画(1 seed の目視) |
|---|---|---:|---:|---:|---:|---:|---|
| B 96gb-int8 | 8step v1.0(run.sh 既定) | 4(3) | 34.5s | 18.2s | 6.1s | 0.25 | 全身・白背景。顔はやや柔らかい |
| | | 5(4) | 41.7s | 25.4s | 6.3s | 0.29 | 同上 |
| | | 9(8、学習どおり) | 69.7s | 53.2s | 6.7s | 0.30 | 同上。髪・ヘッドホンの線がわずかに締まる |
| | 4step v1.0 | 4(3) | 35.4s | 18.8s | 6.3s | 0.22 | **参照の正方形の左右に公園の背景が足される**(プロンプトに無い) |
| | | 5(4、学習どおり) | 42.5s | 25.8s | 6.5s | 0.22 | 同上 |
| A 32gb 級 | 8step v1.0 | 4(3) | 54.0s | 22.0s | 7.3s | 0.24 | 全身・白背景 |
| | | 5(4) | 65.4s | 29.4s | 7.4s | 0.30 | 同上 |
| | | 9(8) | 95.1s | 60.5s | 7.6s | 0.30 | 同上 |
| D h3-fast-engine | 4step v1.1(0.0625)| 3(2) | 7.5s | 5.3s | 2.7s | 0.17 | 全身・白背景 |
| | | 4(3) | 10.2s | 8.1s | 2.7s | 0.30 | 同上 |
| | | 5(4、学習どおり) | 13.0s | 10.8s | 2.7s | 0.23 | 同上、顔は 3 step より締まる |
| | 8step v1.1(既定) | 3(2) | 7.5s | 5.3s | 2.7s | 0.12 | 全身・白背景。前髪の縁がわずかに二重、最も静止に近い |
| | | 5(4) | 13.0s | 10.8s | 2.7s | 0.33 | 同上、締まる |
| | | 9(8、学習どおり) | 24.2s | 22.0s | 2.75s | 0.38 | 同上。後半に薄い灰色の背景のもやが出る |

読み取れること(1 seed、1 参照なので傾向まで):

- **時間は評価回数に正比例**(1 評価あたりの時間は step 数によらず一定)。学習どおりの回数にすると、8step LoRA は 4 → 9 step で
  denoise が 2.9 倍(B 34.5 → 69.7s、A 54 → 95s、D 7.5 → 24.2s)、4step LoRA は 4 → 5 step で +1.2 倍。
- **評価回数の差は画の「締まり」と「動きの量」に出る**。評価 2〜3 回は顔の線がやや柔らかく、動きも少ない(コマ間差 0.12〜0.25)。
  評価 4 回以上で線が締まり、動きが増える(0.29〜0.38)。構図・同一性・背景は評価回数では変わらなかった。
- **LoRA の違いの方が評価回数より大きい**。B で 4step v1.0 は 16:9 のキャンバスに対して参照の外側に背景を作る(C' の短辺 2048 で
  見た現象と同じ。4step LoRA のプロンプト追従の強さ、15.20 の指摘どおり)。8step v1.0 / v1.1 は作らない。D の 4step v1.1 は作らなかった
  (版と強度の差)。
- movie-server の既定「8step v1.0 を 4 step(評価 3 回)で回す」(2026-09-09 の A/B)は、今回の 1 seed でも妥当。学習どおりの 9 step
  は 2 倍のコストに対して線がわずかに締まる程度で、A/B の「8 step の優位は確認できず」は評価 7 回と 3 回の比較だったが、8 回でも結論は変わらない。
- h3-fast-engine の既定(8step v1.1、評価 2 回)は最も静止に近く、前髪の縁にわずかな二重が残る。動きのある内容や細部の締まりが要るなら
  `steps=5`(評価 4 回、+5.5s)が次の段。4step v1.1 の評価 4 回も同じ時間で選べる。
- 数え方そのものは「N step = 評価 N−1 回」のまま各アプリに残っている。直すなら API の意味を変えるより、UI の表示を「評価回数」にする
  か、各アプリの既定値をこの表で選び直す方が安全。

要点は movie-server 側の `docs/h3-preset-guide-20261209.md` §5 に集約し、各アプリの README はそこを指す。

成果物: `data/bench-20261209/`(mp4、JSON、コマ並べ、計測スクリプト `run_ms.sh` / `run_fe.sh` / `evals.sh` / `flicker.py`)。
