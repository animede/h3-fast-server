# h3-fast-server 設計(2026-12-08、着手時点)

MiniMax-H3 を「固定の形で全部常駐させ、1 本数秒で返す」ことだけに絞ったエンジン。汎用の
diffusers-movie-server(モード切替・VRAM 級ごとの分岐を持つ)とは別物で、相互に依存しない。
根拠となる実測は realtime-narration-video の `docs/h3-speedup-history-2026-12.md` /
`h3-low-vram-history-2026-12.md` / `h3-techniques-portability-2026-12.md` §6〜§8。

## 決めたこと

| 項目 | 決定 |
|---|---|
| 最初の対象 | **32GB Blackwell**(RTX 5090 / PRO 系)。24GB・非 Blackwell は後 |
| モード | 第 1 段は ref2va(参照画像 + 音声の固定)。第 2 段で fl2va / t2va を同じ常駐で |
| キャンバス | 352×640 と 640×352(第 1 段は 352×640 のみ)。416×768 は後の候補 |
| クリップ | 7.29 秒以内(Sol の固定長 52 潜在)。長い音声は分割して先頭・末尾の固定でつなぐ |
| step | ref2va 3 step(評価 2 回、8 step 用 LoRA v1.1。4 step 用は選択肢)。t2va は 4 step(専用 LoRA が無い) |
| 量子化 | transformer_ref: NVFP4(Q/K/V は W4A8)。キャッシュは配布せず初回起動で作る(ライセンス確認後に再検討) |
| TE | Qwen3-VL 32B bnb-4bit・51 層、LM 層はピン留めホストから窓付きストリーム |
| デコード | Sol-H3-VAE 高速エンジン、形ごとに起動時に構築、fp32 本体は構築後に CPU へ |
| 書き出し | ffmpeg(x264 veryfast・CRF 16、hqdn3d を同じ符号化で) |

## 常駐(起動後は動かさない)

TE(窓付きストリーム、残留 ~1GB)/ transformer_ref NVFP4 ~13GB / video VAE エンコーダ + audio VAE(参照・端点・音声の符号化)/
Sol 実行体(352×640・固定長 52、~7.8GB)。目標ピーク: 26〜27GB(32GB 構成の実測 26.5GB)。

## 生成の 1 本(ref2va)

1. 参照画像はそのまま渡す(切り出しは `ref_crop` の任意指定。2026-12-09 の実測で、正方形の全身画を 16:9 に切ると顔アップへ流れた)。埋め込み(プロンプト + 参照)はキャッシュ
2. 音声を audio VAE で符号化し、条件行として固定(vocal_lock)
3. 先頭・末尾の潜在を端点画像の符号化で置き換えて固定(端点は符号化結果をキャッシュ。末尾は静止 22 コマの符号化)
4. デノイズ(評価 2 回)。前の本のデコードと重ねる
5. Sol でデコード(固定長に詰め、実コマに切り出し)→ ffmpeg へ生のコマを流して書き出し

## 入れる部品と出どころ(移植元: diffusers-movie-server `backends/minimax-h3`)

| 部品 | 移植元 | 備考 |
|---|---|---|
| NVFP4 / W4A8 線形層、量子化キャッシュの作成と読み込み | `core/pruned.py`(CKNVFP4Linear / CKW4A8Linear、quantize_kitchen_names、キャッシュ) | 最大の移植。pruned transformer の modeling も同梱(multimodalart 配布のコード) |
| TE の窓付きストリーム | `core/testream.py` | ほぼそのまま |
| turbo LoRA の実行時適用と融合(compile 下は新テンソル出力) | `core/runner.py` `_TurboLoRALinear` | |
| ブロック compile | `core/pruned.py` `compile_transformer_blocks` | |
| vocal_lock(音声行の固定) | `core/runner.py` `_build_vocal_lock_latents` / `_inflate_vocal_lock_condition_rows` | |
| 先頭・末尾固定 | `core/runner.py` `_build_frame0_pin_latents` / `_apply_frame0_pin` / `_apply_last_pin` + LoopSchedulerStep フック | |
| 埋め込みキャッシュ・参照の prefix cache | `core/runner.py` `_prompt_embeds_cache_*` / `_encode_ref2va_prompt_prefix_cached` | |
| Sol アダプタ | `core/runner.py` `_SolDecodeVAE` | Sol のコードは HF から取得(Apache-2.0) |
| ffmpeg 書き出し | `core/runner.py` `_mux_mp4_ffmpeg` | |

外すもの: モード切替の段取り、group offload、LOWVRAM の分岐群、LTX / 画像、FBC・各種キャッシュ、hires、バッチ。

## 構成(予定)

```
h3fast/
  config.py     プロファイル(32gb-blackwell)と固定値
  quant.py      NVFP4 / W4A8 線形層、量子化キャッシュ
  te.py         TE の読み込み・ストリーム・埋め込みキャッシュ
  lora.py       turbo LoRA の適用・融合・compile
  pins.py       vocal_lock、先頭・末尾固定
  sol.py        Sol アダプタ(事前構築、固定長、uint8)
  engine.py     常駐の組み立てと generate_ref2va
  mux.py        ffmpeg 書き出し
  api.py        FastAPI(同期 / ジョブ / チャンク配信)
  mcp.py        MCP ツール
scripts/        setup(依存と重みの取得、量子化キャッシュの作成)
```

## 順序

1. ref2va 最小エンジン(quant / te / lora / pins / sol / engine / mux)で、352×640・7.29 秒クリップの連続生成 4.2s(PRO 6000)を再現
2. fl2va / t2va を同じ常駐で(5 秒クリップ 4s 級の確認。base の compile を効かせる)
3. ワークフロー(分割・固定・結合)→ API → MCP → setup → README(日英)

## 進捗(2026-12-08)

- 骨格(LICENSE / NOTICE / requirements / pyproject)と設計を置いた。
- 自己完結の部品を移植元から機械的に取り出し、構文と未定義名の検査を通した(環境変数の既定を固定プロファイル向けに整理):
  `quant.py`(pruned.py 全体)、`te_stream.py`(testream.py + TE diet)、`sol.py`、`lora.py`(ラッパー・融合・形式判定・スケール)、
  `pins.py`(vocal_lock・先頭・末尾固定)、`prompt.py`(埋め込みキャッシュ・参照 prefix cache・参照符号化・timesteps)、`mux.py`。
  まだ import して動かしてはいない(エンジン本体が無い)。
- `docs/port-notes-*.txt`: engine.py を書くときの手本として、移植元の generate_ref2va(1,004 行)/ transformer_ref の読み込み /
  TE の読み込み / deferred decode / LoRA 適用を切り出したもの。設計に沿って段取りを削り、常駐前提で書き直す。
- `config.py` / `engine.py` を書き、常駐エンジンが実機(PRO 6000)で通った: 読み込み 47〜52s、6〜6.9 秒クリップ 4.3〜4.8s
  (denoise 3.1〜3.4、Sol decode 0.6、書き出し 0.45)、画は本番同等(目元のちらつき 2.31、口と音声の相関 0.39、端点 33dB)。
- デモ GUI(:8795、`run_demo.sh`)を常駐エンジンに直結(`backends/native.py`、H3FAST_BACKEND=native 既定)。起動時に灰色画像 +
  無音の最短クリップで暖機(45s)。`GET /api/debug/mem` で常駐の内訳。
- VRAM: 末尾固定の静止 22 コマ符号化が +10GB(ピーク 38.5GB)→ その間だけ transformer_ref(12.97GiB)を pinned へ退避(`_PinnedPark`)、
  video VAE(4.85GiB)は符号化の窓以外は退避 → 常駐 22.7GB・ピーク 25.6〜26.0GB。速度は不変。
- 新しい参照ごとの初回コスト 22〜25s の内訳: TE の参照 prefix 符号化 14〜16s(**視覚塔が 7.4〜7.8s、LM は 0.25s** —
  1 枚の ViT で 7 秒は異常、torch profiler で追う。`scripts/probe_te_prefix.py`)+ 端点の符号化 2.5〜4s(退避込み)。

### 未解決(次のセッションで)

1. **全身の参照が顔アップに寄る** → 12-09 夜に要因を特定(「顔のアップに寄る要因の切り分け」節)。r-n-v 由来の固定プロンプトが原因で、
   蒸留経路でもプロンプト(肯定形のショットサイズ)は効く。固定文を外し、プロンプトを呼び出し側の引数にした(同節末尾)。以下は当時の記録。
   プロンプト(`framing` auto/medium/full)は蒸留経路(CFG なし)では効かない(← 否定形・「Framed exactly like」の文だったため)。
   対策候補を実装済み・未検証: `pins._apply_static_prior`(環境変数 `H3FAST_PRIOR_SIGMAS=0.9,0.8`)— 生成側の映像行を
   端点画像の静止潜在 z で `x = 0.1·z + 0.9·ε` から始め、σ 格子を [0.9, 0.8, 0] に差し替える(評価 2 回のまま)。
   検証手順は `scripts/sweep_prior.sh "0.9,0.8" 1005 1008 1009 1011 1006 1012`(寄った seed 1005/1008/1009/1011 と寄らない 1006/1012 を
   `data/d8dc28c14cb0/chunk-001.wav` で回し、`scripts/drift_metric.py` = 参照との 44×80 グレー相関(全身 ≈1.0、顔アップ ≈0.3)で判定)。
   効かなければ「逸脱検知(フレームと参照の相関)+ 別 seed で自動リトライ」。口の動きが弱くならないかも見る。
2. 視覚塔 7.5s の原因(上記)。
3. ホスト RAM: エンジンは pinned で ~36GiB(TE 13 + transformer_ref マスター 13 + VAE 4.85 + Sol 参照 fp32)。他アプリと同居すると
   125GB の箱でも OOM killer に落ちた(2026-12-08 12:58)。配布条件は「32GB GPU + RAM 64GB 以上、単独」。
4. ~~ディスク~~ → 2026-12-08 に整理して空き 14GB → 110GB。消したのは flux2-klein-ref2i 系の models、embeddinggemma-2 の jawiki 索引(HF の LTX-2.5-Diffusers は ltx2_5 の既定 decoder が使うので一度消して取り直した)。同一内容のモデル 7 件(Sol-H3-VAE ↔ Open-H3-Regenerate-2K など)はハードリンクにまとめた。残りの候補(30 日以上未読): ComfyUI/models 121G、HF Qwen-Image 系 93G・3D 系 75G、local-image-studio 41G。
5. その先: fl2va / t2va を同じ常駐で(base compile フックの修正、t2va は 4 step)→ ワークフロー → API(同期 / ジョブ / SSE)→ MCP
   → 導入スクリプト(キャッシュは初回に作る)→ README 日英 → GitHub `animede/h3-fast-server`(公開/非公開はユーザー確認)。

### 起動のしかた(この箱)

```
systemd-run --user --unit aivis-$(date +%s) -p OOMPolicy=continue --setenv=CUDA_VISIBLE_DEVICES=1 \
  -p WorkingDirectory=$HOME/AivisSpeech-Engine $HOME/AivisSpeech-Engine/.venv/bin/python run.py --use_gpu --port 10101
systemd-run --user --unit h3fast-demo-$(date +%s) -p OOMPolicy=continue --setenv=CUDA_VISIBLE_DEVICES=0 \
  -p WorkingDirectory=$HOME/h3-fast-server -p StandardOutput=file:/tmp/claude-1000/h3fast-demo.log -p StandardError=file:/tmp/claude-1000/h3fast-demo.log \
  $HOME/h3-fast-server/run_demo.sh
```
`--scope` ではなく service にする(scope は起動したシェルが死ぬと道連れ)。`pkill -f` は自分のシェルに当たるので使わない。

## 方針転換(2026-12-08 夕): 汎用の高速 H3 へ

r-n-v(トーキングヘッド)向けの前提をエンジンの既定から外し、H3 本来の能力(t2va / fl2va / ref2va、場面の生成、H3 自身の音声)を
速くするエンジンにする。ユーザーの決定: **32GB を守る・最初は t2va・形は 352×640 と 640×352・1 本 7.29 秒まで**。

### 既定から外して「任意指定」に下げるもの(コードは残す)
先頭・末尾の固定(pins)、vocal_lock(音声行の固定)、固定のプロンプト文、静止潜在を混ぜる処理(H3FAST_PRIOR_LEAK)、hqdn3d、
参照の縦横比切り出し(2026-12-09 に既定 off、`ref_crop`)、音声で分割するワークフロー。これらは「静止した人物が話す」用の誘導で、場面の生成ではカメラの動き・
場面転換・環境音を禁止してしまう(顔アップへ切り替わるのは ref2va の学習した判断で、一般用途では能力)。

### 段階 A: t2va(常駐 1 系統 + 切替)
1. base `transformer` を ck-w4a8 キャッシュ(12.5GB、`transformer_base_pruned_ck_w4a8`)から読み、fl2v turbo 4 step LoRA(base にも
   効く。movie-server と同じ)を融合、compile。評価回数の既定は 4(蒸留 LoRA の設計値。3 は速度優先の選択肢)。
2. 32GB では ref と base を同居させない。使わない方は `_PinnedPark` でピン留めホストへ退避し、モード切替で入れ替える(13GB、目標 1〜2 秒)。
   pinned RAM は +12.5GiB(計 ~48GiB)。配布条件の RAM 64GB は厳しくなる → 要再計測。
3. Sol の 640×352 実行体: 2 つ常駐は 32GB に入らない見込み(1 つ 7.8GB)。構築時間と退避可否を測り、「形ごとに構築して退避」か
   「1 形だけ常駐 + もう 1 形は VAE デコード」を選ぶ。
4. t2va は参照画像が無いので TE の視覚塔(7.5s)を通らない。文章だけの符号化(0.3s 級)なので、本ごとにプロンプトが変わっても
   初回コストは小さい(埋め込みキャッシュは不要になる)。
5. API: `mode=t2va`、prompt / seconds / canvas / seed / steps。GUI にプロンプト欄とモード。
6. 画質の確認: 3 プロンプト × 2 形で、評価 4 回と 3 回、movie-server の 96GB 構成(8 step・bf16)の出力を基準に比べる。
   「速くなるだけで H3 の性質は保つ」の検証はここ。

### 段階 B 以降
fl2va(同じ base、端点画像の符号化を再利用)→ ref2va を任意指定の固定・vocal_lock 付きで残す → base の NVFP4 キャッシュ
(bf16 pruned 38GB の取得、ディスク余裕 110GB)→ 次の本の TE を前の本のデノイズの裏で先読み → 導入スクリプト・README。

### 今日の構図の検証(ref2va、トーキングヘッド用途の知見として残す)
- 寄りは 1 回目の評価(t=0)で決まる。x0 推定と端点の静止潜在の cos: ≈0.91 きれいな全身 / 0.75〜0.85 二重露光 / <0.55 顔アップ。
  従来設定は 12 seed 中「きれい」は 1 本だけ(寄り 8、二重露光 3)。
- 初期ノイズに端点の静止潜在を 0.5〜1% 混ぜる(`H3FAST_PRIOR_LEAK`、σ 格子は従来のまま)と 12/12 がきれいな全身、目元のちらつき・口の動きは
  従来並み、時間不変。5% 以上は参照の目の細部が重なってちらつく。σ<1 から始める静止プライアはちらつき 3 倍、ぼかした潜在は出力もぼける。
- 検知してやり直す方式は平均 +1.5s・最悪 +5s で、中間の値で通った本に二重露光が残る。
- `pins._apply_static_prior` の添字の不具合(video_indices を latents の添字に使用 → CUDA assert)を修正。
- 計測: `scripts/drift_metric.py`(構図)、`scripts/mouth_metric.py`(口と音声の相関・目元のちらつき・二重露光)、`scripts/sweep_prior.sh`。

### 段階 A の結果(2026-12-08 夜、PRO 6000 で 32GB の構成を模擬)
- 計測(`scripts/probe_stage_a.py`): base の読み込み 1.5s / 12.5GB(ck-w4a8 キャッシュ、fl2v 4 step LoRA 312 層・強度は metadata の 1.0、
  映像 shift 6)。ref ⇔ base の切替は復帰 0.35〜0.46s・退避 0.05s(初回だけ pinned 作成 12〜13s)。Sol の実行体は 1 つ 7.8GB で
  2 つ常駐は 30.5GB → 1 つだけ常駐し、形が変わると「捨てる → fp32 本体を GPU へ → 構築 → 本体を CPU へ」(3.5〜3.9s、ピーク 31.2GB)。
- t2va 7.29s・評価 4 回: 7.4s(文章の符号化 0.36、denoise 6.0 = 1.5 × 4、Sol 0.6、書き出し 0.4)。評価 3 回は 5.9s だが 640×352 で標識が
  浮くなどの破綻 → 既定 4 回。6 秒クリップは 7.1s。カメラの移動・雨の反射・波・エンジン音まで出る(H3 本来の場面生成)。
- 実装: engine に base を 2 系統目として常駐(ref を退避してから読む)、`_use_variant`、`_ensure_sol_shape`、`generate_t2va`、
  warmup は両系統。API `mode=t2va|ref2va`、GUI にモード・プロンプト・長さ。固定・hqdn3d は既定 off(ref2va の任意指定)。
- 残り: 画質の基準比較(movie-server 96GB・8 step・bf16 と同じプロンプト・seed)。fl2va。

### Sol の作り直しのピークを下げた(2026-12-09 朝)
- 原因: 形が変わるたびに fp32 本体 6.5GB を GPU へ戻して構築していた(ピーク 31.2GB、3.5〜3.9s)。
- 高速実行体(NonCausalFast3)は構築時に本体の重みを `.detach().to(bf16).contiguous()` で自前コピーし、形 (T,H,W) に依存するのは
  作業領域(4.6GB)と幾何だけ。そこで最初の構築が済んだら本体の attention/FF の重みの `.data` を実行体の bf16 テンソルへ差し替えて
  GPU に常駐させる(`H3_SOL_SHARE_WEIGHTS=1`、`sol._share_engine_weights`)。以後の構築は同じテンソルが返るのでコピーも転送もない。
  w1/b1 だけは実行体側が interleave(gate/up 交互)した並びなので、本体にもその並びを持たせ `kernels._interleave` をそのテンソル
  だけ素通りさせる。本体の forward(参照エンジン経路 `_run`)はこの後は使えない → 例外にした(形は固定プロファイル内に限る)。
- 検証(`scripts/probe_sol_rebuild.py`): fp32 本体から構築した実行体と uint8 出力がビット一致(両形・2 周)。本体固有の常駐は
  0.03GB(共有分 3.27GB は実行体の重みそのもの)。
- 実機(デモ、横 → 縦 → 横): 再構築 1.14〜1.38s(前 3.5〜3.9s)、再構築を含む decode 相のピーク 25.7GB(denoise 相 25.5GB と同等。
  前 31.2GB)。常駐は変わらず 22.7GB(起動直後)/ 23.35GB(warmup 後)。生成全体のピーク 25.5〜25.7GB。

### 形(解像度)を上げたときの t2va(2026-12-09 昼、`scripts/probe_shapes.py`、素材 `data/probe-shapes-20261209/`)
H3 は幅・高さとも 32 の倍数のみ(432 は不可)。7.25s・評価 4 回・seed 11、各形 2 回目(定常)の値。

| 形 | 潜在/コマ | 全体 | denoise(1 評価) | Sol decode | ピーク | 常駐(Sol 実行体込み) |
|---|---|---|---|---|---|---|
| 352×640 / 640×352 | 880 | 7.9〜8.1s | 6.5s(1.6s) | 0.66s | 25.2GB | 23.0GB |
| 448×768 / 768×448 | 1344(1.53×) | 11.9〜12.2s | 10.1〜10.3s(2.5s) | 0.94s | 28.7GB | 25.4GB |
| 576×1024 / 1024×576 | 2304(2.62×) | 24.0〜24.5s | 21.2〜21.7s(5.3s) | 1.6〜1.7s | 35.9GB | 30.4GB |

- 長辺 768: 実時間比 1.65 倍、32GB に収まる(ピーク 28.7GB)。未知の形の Sol 初回構築は 2〜3s(JIT 込み)、以後 1.7〜3.0s。
- 長辺 1024: 実時間比 3.3 倍。denoise の活性化で 35.9GB、Sol 実行体 15.4GB(初回構築 92s の JIT)。32GB では不可。
  形を大 → 小へ変えるジョブは denoise の間だけ古い大きい実行体が残る(1024 → 640 で denoise 32.6GB)。
- 絵は 3 形とも破綻なし(同 seed・同プロンプトで構図は変わる)。

### (A) 形・長さの事前構築と (B) VRAM の時間分割(2026-12-09 昼)
- 形は 32 の倍数なら自由(`config.check_shape`: 幅・高さ 32 の倍数・256 以上、潜在/コマ × T ≤ `max_tokens` = 2304×52)。
  長さは「級」(7.25 / 10 / 14.37 秒 = Sol 固定長 52 / 72 / 102 潜在)で、クリップはその級の T に詰めて復号する(級が同じなら作り直しなし)。
  H3 の 1 クリップ上限は 360 コマ → 17k+5 に揃えて 345 コマ = 14.375 秒(15 秒は 362 コマで H3 が拒む)。
- (A) `engine.prepare(width, height, seconds)` / `POST /api/prepare`: 指定した時点で Sol の実行体を作る(gen_lock + decode_lock で
  生成と重ねない)。GUI はキャンバス・長さを変えた 0.6 秒後に呼ぶ。transformer は warmup 後は動的形状で動き、形ごとの再コンパイルは
  起きない(768 / 1024 / 640 / 長さ 243・345 コマで確認)。初めての形は Triton の自動調整で 63〜69 秒(ディスクにキャッシュされ、
  次回以降は 1.7〜3.0 秒)。
- (B) `Profile.vram_timeshare=True`: クリップの最初に Sol の作業領域を解放し(`sol.release_workspace`、352×640 で 4.3GB・1024 で 12GB、
  再確保は torch.zeros で 7ms、出力はビット一致)、decode の間は transformer を pinned へ退避(`_park_transformer_for_decode`、
  復帰は次の本の `_use_variant` で 0.35s)。前の本の decode と次の denoise の重ね合わせは止まる(decode は gen_lock の中)。
  最初は解放を denoise 直前に置いたが、それだと文章の符号化と復帰の相がピークになった(1024 で 34.4GB)→ クリップ開始時に移した。
- 実測(t2va、評価 4 回、seed 11、prepare 済み):

| 形 × 長さ | 全体 | denoise | decode | ピーク(前) | 相のピーク(TE / denoise / decode) |
|---|---|---|---|---|---|
| 352×640 × 7.25s | 7.8s | 5.9s | 0.70s | **21.0GB**(25.2) | 19.7 / 21.0 / 18.8 |
| 448×768 × 7.25s | 12.1s | 9.8s | 0.99s | **22.1GB**(28.7) | 19.7 / 22.1 / 18.9 |
| 352×640 × 14.37s(345 コマ) | 17.2s | 14.4s | 1.32s | **23.1GB** | 21.4 / 23.1 / 18.9 |
| 768×448 × 10s(243 コマ) | 18.4s | 15.6s | 1.38s | **23.4GB** | 19.7 / 23.4 / 18.9 |
| 1024×576 × 7.25s | 23.9s | 20.7s | 1.71s | **24.4GB**(35.9) | 20.5 / 24.4 / 20.5 |

  時間の損は無し(352×640 は 7.8s のまま)。1024×576 も 32GB に収まる。352×640 のピーク 21GB は 24GB 級の射程。
- 予算の目安: 352×640 は 14.37s まで、768×448 は 10s まで、1024×576 は 7.25s まで(`max_tokens`)。

### 画角のプリセットと予算の引き上げ(2026-12-09 午後)
- 実用の条件(ユーザー): 長さの級はそのまま(選択で切り替え)。よく使う画角を選べるようにする(長辺 640 / 768 / 1024 / 1280 × 16:9・4:3・
  それぞれの縦。YouTube / TikTok / スマホ縦を含む)。ref2va の音声は WAV で 15 秒まで 1 本。複数本をつなぐ口合わせは H3-lipsync 側の
  高速オプションにする(このリポでは 1 本 ≤ 14.37s を速く作ることに絞る)。
- 長辺 1280 / 1024×768 の実測(t2va 7.25s、評価 4 回、seed 11、`scripts/probe_shapes.py <dir> 1024x768 768x1024 1280x704 704x1280`、
  素材 `data/probe-shapes-large-20261209/`。2 回目 = 定常):

| 形 | 潜在/コマ | 全体 | denoise | decode | ピーク(TE / denoise / decode) | 常駐 |
|---|---|---|---|---|---|---|
| 1024×768 / 768×1024 | 3072 | 35.0s | 31.0s | 2.2〜2.3s | 20.4 / **25.9** / 25.4GB | 20.4GB |
| 1280×704 / 704×1280 | 3520 | 43.4〜43.5s | 38.8s | 2.6s | 22.7 / 27.0 / **28.5GB** | 22.7GB |

  どちらも 32GB に入る(時間分割あり)。実時間比は 4.8 倍 / 6.0 倍。初めての形の自動調整は 110s / 130s で、その間のピークは
  33.5GB / **38.0GB**(常駐 +15GB)。本物の 32GB 機では transformer を載せたままの暖機は 1280 で溢れるので、`engine.prepare(..., park=True)`
  (構築の間 transformer を pinned へ退避、次の生成で 0.35s かけて戻る)を暖機スクリプトで使う。
  **転置した形(768×1024、704×1280)は初めてでも 3.8〜4.9s** で作れた: quack の自動調整の鍵は GEMM の大きさ(= トークン数)で、
  縦横は同じ鍵になる。暖機は横だけで足りる。
- 予算 `max_tokens` を 2304×52 → **3520×52 = 183,040**(1280×704 の 7.25s)に上げた。これで 1024×768 7.25s、1024×576 / 768×576 10s、
  768×448 / 640×480 / 640×352 14.37s が入る。1280×960(249,600)と 1024×576 14.37s(235k)は予算外(32GB で未確認)。
- プリセット `config.PRESETS`(`Preset(id, aspect, long_edge, gen, out)`): 生成は 32 の倍数の形 `gen`、書き出しは配信サイズ `out` に
  mux の `-vf scale=W:H:flags=lanczos` で拡縮(16:9 の 768 → 768×432、1280 → 1280×720、640 → 640×360。差は 2〜4%)。4:3 と 1024×576 は
  そのまま。`GET /api/presets` が一覧(各プリセットで使える最長の級 `max_seconds`、予算外は None)。`POST /api/jobs` / `/api/prepare` は
  `preset=16:9-768` か `canvas=WxH`(自由入力)。GUI は画角の select(予算外は選べない、選ぶとキャンバスと秒の上限が入る)。
- ref2va のチャンク長 `workflow.MAX_CLIP_SECONDS` 7.25 → **14.37**(15 秒までの WAV は 1 本)。短い級に揃えたいときは `clip_seconds=7.25`
  (form)。それより長い音声は従来どおり静かな所で分けてつなぐ。
- 暖機スクリプト `scripts/prewarm_presets.py`: 全プリセット × 使える級(同じ (T,H,W) は 1 回)を `prepare(park=True)` で順に作る。
  結果は quack の自動調整(`~/.quack/cache/*.autotune.json`、これが 60〜130s の正体。空にすると 1 本目が 73s に戻るのを確認)と
  Triton のカーネル(`~/.triton/cache`)としてその OS ユーザーのホームに残り、再起動後も効く(`/tmp/animede/*` の cute DSL キャッシュは
  再起動で消えるが数秒で作り直せる)。**機械ごとに 1 回**でよく、済んでいる組は 1〜3s で抜けるので何度走らせても害はない。
  やり直しが要るのは torch / Triton / quack / cutlass の更新、GPU の変更、キャッシュの削除、別の OS ユーザーで動かすとき。
- 動作確認(2026-12-09 14:35、デモ経由、prepare 済み・暖機済み):
  - ref2va 4:3-640(640×480)× 14.3 秒の WAV を 1 本: 30.4〜34.4s、ピーク 25.1GB、345 コマ、口は動き破綻なし。内訳 denoise 11.1〜12.5s
    (評価 2 回)、decode 1.7s(+Sol 作り直し 2.9s、直前が別の形だったため)、**文章 + 参照の符号化 11.7〜13.7s**(t2va は 0.36s)。
    ref2va の次の律速はこの符号化(TE の視覚塔、design 未解決 (2))で、1 本 14 秒なら全体の 4 割。
  - t2va 16:9-768 × 7.25s: 13.7s(Sol 作り直し 1.65s 込み)、出力 768×432(配信サイズへ拡縮)、ピーク 22.2GB。
- 全プリセットの暖機の実測(`scripts/prewarm_presets.py`、32 組、初めて 7 組、計 724s、`data/prewarm/prewarm-20261209.json`):
  初めての組の構築は 64〜124s(トークン数に比例)。**その間のピークは transformer を退避しても 29.4GB(137k 潜在)〜36.5GB(176k)**
  (累積ピーク。1280×704 の 183k は probe で 38.0GB)。つまり本物の 32GB 機では、おおむね 140k 潜在を超える組の「初回の自動調整」は
  載らない(定常の生成は 28.5GB で載る)。対策の候補: (1) 同じ GPU・同じ版で作った `~/.quack/cache` を配布物に同梱する(鍵は GEMM の
  大きさと版・GPU)、(2) 32GB 機のプリセットは初回だけ小さい級で作る、(3) quack の自動調整の一時メモリを減らす(未調査)。
  暖機スクリプトは組ごとの `build_peak_gb` を記録するようにした(次回から組ごとの値が出る)。

### ref2va の符号化の短縮: TE の vision tower の patch_embed(2026-12-09 夕)
- 計測の切り分け: `text_encode_s` は gen_lock の待ちを含んでいた(2 本目 13.7s は待ち)。`queue_wait_s` を分けた。
  本当の符号化は「参照プレフィックス 781 トークンで 10.7s」(`single ref-prefix cache MISS`)。参照画像が同じなら prefix cache が効き、
  プロンプト + 参照が同じなら prompt_embeds cache で 0 になる。
- 内訳(`scripts/probe_te_prefix.py`、TE だけを engine と同じ手順で作る): processor 0.01s、**vision tower 7.3〜7.6s**、LM 51 層の計算 0.15s、
  ストリーム(pinned → GPU、窓 2)の上乗せ 0.3s(窓 8 でも全層 GPU でも同じ)。つまり LM のストリームは律速ではない。
- vision tower の中身(`scripts/probe_te_vision2.py`、cProfile + 部品ごとの時間): **patch_embed(Conv3d、kernel = stride = (2,16,16)、
  3 → 1152ch)1 回で 7.5〜14s**、ブロック 27 段は合計 0.03s。bf16 の Conv3d はこの形だと cuDNN に乗らず(cuDNN を無効にしても同じ時間)、
  PyTorch の素朴な経路に落ちている(fp32 なら 0.6ms、channels_last_3d の bf16 なら 1ms)。
- 対策(`te_stream._patch_embed_as_linear`、`H3_TE_PATCH_LINEAR=1` 既定): stride = kernel の畳み込みはパッチ行列 × 重み行列そのものなので、
  重みを (1152, 1536) に並べ替えた Linear に置き換える。0.1ms。出力は bf16 の丸め 1 ulp 以内(最大差 0.016、平均 5e-8)。
- 等価性(`scripts/probe_te_patch_equiv.py`): 参照プレフィックスの埋め込み hidden[50] は conv と linear で平均差 0.20(|h| 平均 1.76)、
  トークンごとの cos の中央値 0.9994・最小 0.73。ただし **conv(bf16)と conv(fp32 → bf16)の差もまったく同じ大きさ**(平均差 0.21、
  cos 中央値 0.9993・最小 0.73)なので、これは Qwen3-VL が bf16 の丸めに元々敏感なだけで、Linear 固有の誤差ではない。
  同じ素材・同じ seed の動画は見た目同等(フレーム一致ではない: PSNR 平均 21dB。拡散が 1 ulp の違いを別の揺れにする)。
- 結果(デモ、640×480 × 14.3s の WAV、参照画像を変えて prefix cache 未命中): **prefix 10.7s → 0.4s**、`text_encode_s` 11.7 → 1.1〜1.2s、
  1 本 34.4 → 20.5〜24.1s。warmup の 1069 トークンも 14.7 → 0.7s。
- 残りの内訳(14.3s の ref2va 1 本 20.5s): denoise 11.3s(評価 2 回・345 コマ)、**prepare 4.9s**(参照 + 先頭固定の VAE 符号化 1.5s、
  末尾固定の静止 22 コマ符号化 2.9s(画像が変わったとき。同じ画像ならキャッシュ)、transformer_ref の退避/復帰 0.4s)、decode 1.8s、
  mux 0.9s、切替 0.4s。次に削るなら末尾固定の 22 コマ符号化(コマ数を減らすか、固定を任意指定にする)。

### 末尾固定の符号化を削る(2026-12-09 夕)
- 従来: 末尾固定(`last_frame`)は指定画像の静止 22 コマ(17+5)を video VAE で符号化し末尾 2 潜在を使っていた(640×480 で 2.9s、
  一時 +10GB → その間 transformer_ref を退避 0.4s)。
- VAE の符号化は 17 コマのチャンクごとに独立(`_encode` は 17 の倍数に末尾コマの繰り返しで詰め、チャンクごとに `_encode_clip`、
  `token_drop=3`)。静止画なら全チャンクが同じ入力なので、**22 コマの末尾 2 潜在 = 静止 5 コマ(17 に詰める)の先頭 2 潜在**(ビット一致、
  `scripts/probe_last_pin.py`)。さらに 5 コマを詰めずに `_encode_clip` へ通すと 0.6s・+3GB(チャンク内の正規化の統計が違い、潜在の差は
  最大 1%・平均 0.02%。posterior のサンプルノイズ(平均 2.5%)より 2 桁小さい)。
- 実装 `pins._encode_static_last_latents`: `H3_LAST_PIN_ENCODE=clip`(既定、0.6s・+3GB)/ `exact`(5 → 17 に詰める、1.4s・+10GB、従来と
  平均差 5e-6)。posterior のノイズは従来と同じ位置・同じ dtype(autocast の fp16。float32 にすると乱数列が変わる)で引く。
  transformer_ref の退避は一時メモリの見積り(clip: 3.1GB × 画素数/(640×480))が `H3_LAST_PIN_PARK_GB`(既定 6)を超えるときだけ
  (640×480 / 768×448 は退避なし、1024×576 以上は退避)。
- 結果(デモ、参照画像を変えてキャッシュ未命中): 640×480 × 14.3s の ref2va 1 本 **prepare 4.9 → 2.2s、全体 24.1 → 21.3s**(符号化の窓 2.0s =
  VAE の復帰 + 参照 + 先頭 + 末尾)。1280×704 × 7.2s(退避あり)は符号化の窓 2.5s、ピーク 19.0GB。動画は見た目同等(同 seed でもフレームは
  一致しない: 固定潜在が僅かに変わると拡散の揺れが変わる。PSNR 平均 19.8dB)。
- 14.3s の ref2va 1 本 21.3s の内訳: denoise 11.3s、decode 1.7s(+ 形が変わったときの Sol 作り直し 3.2s)、prepare 2.2s、符号化 1.2s、
  mux 1.2s、切替 0.4s。残りの大物は denoise(345 コマ × 評価 2 回)だけ。

## ref2va が顔のアップに寄る要因の切り分け(2026-12-09 夜)

症状: r-n-v 由来の構成(h3-fast-server の ref2va)では、全身の参照画像でも極端な顔アップ(目が画面を埋める)になる。
story-studio や公式の経路では起きない、との指摘を受けて `scripts/probe_drift.py` で条件を変えて比べた(640×480、同じ参照・音声・seed、
判定は接写シートの目視と `drift_metric` 相関。負の値は極端な寄り、0.3 前後が胸上、0.7 以上で全身)。
結果は `data/probe-drift-20261209/`(基準・`8step/`・`lora0/`・`w4a8/`・`prompt/`・`prompt2/`)。

**要因ではなかったもの**(どれを変えても極端な寄りのまま): 端点固定の有無、参照の短辺(768/1024)、steps(評価 2〜4 回)、vocal_lock、
sage ↔ native attention、ck-nvfp4 ↔ ck-w4a8(w4a8 は全身文でも二重像)、TE の patch_embed の Linear 化、キャンバス(1280×704 でも同じ)。

**要因**は 2 つ:

1. **プロンプトに「肯定形のショットサイズ」が無い。** r-n-v の `_PROMPT_BASE` + 「Framed exactly like the reference image, the same
   camera distance」は、モデルにとって画角の指定になっていない。LoRA を外して 8 回評価しても r-n-v 文は極端な寄り(K)、中立文は胸上(L)、
   「Full body shot: the whole body from head to feet stays visible…」を足した文だけが全身(M、相関 0.74)。`_PROMPT_BASE` の文ごとの
   切り分け(V〜Y)では「to the camera, front-facing or three-quarter view」も「No hand gestures … exaggerated facial expressions」の否定列挙も、
   それぞれ単独で中立文を極端な寄りへ変え、どちらか片方を抜いても寄る。発話・リップシンクの文はそれ自体が「顔の寄り」を含意し、参照画像の
   構図は弱くしか効かない。story-studio は肯定形のショットサイズ(「Medium shot from the waist up」等)を必ず書き、
   否定形は逆効果と明記し(`dialogue_prompt.py`)、それでも寄りカットは 4 本に 1 本崩れるので顔の高さを測って seed を変えて作り直している
   (`facecheck.py`、顔の高さ 0.6 超で寄りすぎ)。
2. **4 step 用 LoRA(lightx2v ref2v 4step v1.0 768p)の顔への引き。** 全身文(I)でも 2 回評価では顔アップと全身の二重像になる。
   同じ 2 回評価でも **8 step 用 v1.1** なら全身文で二重像なく全身(相関 0.34、目視で全身)。開発ノート 15.20 の
   「4 step 用は 3 seed 中 2 seed で顔が寄る」と一致。なお story-studio の既定 LoRA は Pika Flex(renoise 6 回評価)で lightx2v 4 step
   ではない(`H3_LORAS["standard"]`)。

**位置づけの確認(ユーザー)**: このエンジンは実時間用ではなく「汎用の H3 高速生成エンジン(プリセット)」のデモで、参照に顔があるとは
限らない。よって顔検出や発話前提の対策は取らず、次のように改めた(同日実装):

- **ref2va のプロンプトは呼び出し側の引数**(`/api/jobs` の `prompt`)。エンジンは発話・顔の文を足さない。空なら
  `workflow.DEFAULT_REF_PROMPT`(参照の被写体を保つ一文)だけ。`shot`(""/full/waist/chest)は肯定形のショットサイズを本文の末尾に
  足す補助で、既定は足さない。r-n-v の固定文は `scripts/probe_drift.py` に記録用に残した。
- **LoRA はプロファイルの選択肢** `Profile.lora_ref`(`config.LORA_REF_FILES`: 4step = 最速だが寄りやすい / 8step v1.1 = 同じ 2 回評価で
  構図を守る)。環境変数 `H3FAST_LORA_REF` で切り替える。**既定は 8step**(12-09 夜、ユーザー判断。4step は H3FAST_LORA_REF=4step)。
- **`vocal_lock` は既定 off**(`/api/jobs` の `vocal_lock`。音声が発話のときだけの任意指定)。
- **参照画像による先頭・末尾の固定も任意** `pins`(""=なし(既定、公式と同じ)/ ends = 最初の本の先頭と最後の本の末尾 / all = 全チャンク)。
  従来は常に両端を固定していた(r-n-v の「参照の姿勢に戻す」約束事で、動きのある内容には向かない)。hqdn3d(`nr`)も任意。
- 実機(デモ経路、640×480、全身の参照、shot=full、固定なし、vocal_lock なし)の結果:
  - **クリップ長が残りの要因**。8 step 用 LoRA で 7.25 秒 × 2 本(seed 8 / 1004)は全身を最後まで保つ(`data/4c0537a622e3`、`df1a401ac0ee`)。
    同じ条件で 14.37 秒 1 本(seed 8、`5272341d12e2`)は中ほどで顔アップとの二重像になる。4 step 用 + 両端固定の 14.37 秒(seed 1004)も
    中ほどで胸上へ寄って戻る。345 コマではプロンプトの効きが途中で薄れる。
  - 探索(`probe-drift-20261209/z`、7.25 秒、seed 8)では、デモの短い文(DEFAULT_REF_PROMPT + shot=full)の方が、発話の文を含む
    P_FULL より二重像が少ない(短辺 768 で最も安定)。`drift_metric` の相関は背景の違いで負になるので、判定は接写シートの目視。
  - **8step を既定にして再試行**(seed 1004、`data/f0a16d858e1b` ほか): shot=full + 7.25 秒 × 2 本は 2 本とも全身を保つ。
    shot=full でも 14.37 秒 1 本は中ほどで寄る(seed 1004 / 8 とも)。shot 無し(中立文だけ)は 7.25 秒でも 1 本目が顔アップ、2 本目が胸上。
    → **ref2va の既定クリップ長を 7.25 に戻した**(`workflow.DEFAULT_CLIP_SECONDS`。14.37 は `clip_seconds` で指定可)。
  - **プロンプトの形式が公式でないのが原因では(ユーザー)** → 公式の 6 セクション形式(`skills_cache/h3-prompt-writing/ref-en.txt`、
    <Subject 1> / <Picture 1> / <Audio 1>、[Shot 1])で書いた 4 本(`data/7aa43da2f845` ほか): 14.37 秒 1 本でも seed 1004 / 8 とも
    全身が最後まで保たれ、白背景も参照どおり。**構図の語を入れない公式形式(`19957bf7c142`)でも保たれた**(薄い二重像は残る)。
    平文は 3/3 で崩れたので、形式そのものが主因。
    → `workflow.build_prompt` は、公式形式でなければ公式の 6 セクションに包む(平文と shot の一文は [Shot 1] の本文)。
    t2va も同様に 3 項目(`build_t2va_prompt`)。公式形式はそのまま通す。
  - 包んだ既定文の実機(14.37 秒、seed 1004 / 8): 被写体は最後まで保たれるが、**文なし(「参照どおりに映る」の一文だけ)では顔アップの
    薄い二重像が重なる**(`f6c948cf286d`、`97daca06d67d`)。shot=full を足すときれい(`2fcbeb02e8e1`)。呼び出し側が平文で被写体を具体的に
    書いた場合(髪・服・背景・立ち位置、`0265871b603d` / `d2fb045c50cf`)は手書きの公式形式と同等にきれい。
    **使い方の指針: 被写体と構図を具体的に平文で書けばよい(エンジンが公式形式に包む)。既定文だけに頼らない。**
    t2va の平文も包んで正常(`1b4038fc84a5`)。

### 参照の切り出しが顔アップの最後の要因だった(2026-12-09 夜、性能比較の副産物)

movie-server と同じ入力(768×448、公式プロンプト、seed 1004、1024² の全身画)で h3-fast-server だけが 5/5 本で顔アップへ流れ、
step 数・vocal_lock・LoRA を変えても変わらなかった。差分は参照の扱い: 本エンジンは `crop_to_aspect` でキャンバスの縦横比に中央で
切ってから渡していた(r-n-v の「参照 = 顔」の前提)。16:9 では頭と足が落ち、モデルが欠けた顔を補って顔アップへ流れる。
切り出しを `ref_crop`(API の Form、UI のチェック、既定 off)に下げ、切らずに渡すと 4/4 本で全身を保った。
これまでの検証は 640×480 で、4:3 の切り出しでは全身が残っていたため見えなかった。実測の表は `docs/perf-comparison-techniques-2026-12.md` §5。

### 画像だけの ref2va(2026-12-09 夜)

音声も文章も無い ref2va を受け付ける(公式の ref2va と同じく、参照は画像 1 枚で音も H3 が作る)。API は `audio` と `text` を任意にし、
どちらも無ければ `seconds` を `clip_seconds` 以内の本に等分して作る(各本は独立、seed は本ごとに +1)。プロンプトの包み方は `<Audio 1>` の節を
置かない形(`build_prompt(..., with_audio=False)`、overall_soundscape は「場面に合う自然な環境音」)。engine は参照リストを画像 1 件にし、
vocal_lock は音声が無ければ無効。gateway backend も asset を画像だけにする。

実測(768×448、seed 1004、`data/bench-20261209/imageonly/`):

| 入力 | 時間 | 画・音 |
|---|---|---|
| 公式 6 セクション(`<Audio 1>` の記述が残ったまま)、7.25s | 11.1s | 全身を保つ。音あり(-24dB) |
| 平文「白背景で右手を振る」、7.25s | 7.9s | 全身を保ち手を振る。音はほぼ無音(-91dB。白背景の場面に合う環境音 = 無音) |
| 空プロンプト、5s | 5.5s | **森の背景を作る**(参照の白背景を「背景なし」と解釈)。音あり |
| 平文、14.37s 1 本 | 18.8s | 中ほどで腰上に寄り背景が暗くなる(平文の長い 1 本は崩れやすい、既知) |
| 平文、20s → 6.67s × 3 本 | 8.9 / 7.2 / 14.2s | 1 本目は全身、2 本目(seed 1005)は顔アップ、3 本目は白地に青 |
| 同、pins=all | 8.1 / 7.1 / 7.2s | 悪化: 端点画像が `cover_crop`(16:9 に切る)で頭が落ち、後半の本は崩れる |
| 平文、seed 1005、7.25s | 7.2s | 最初から顔アップ(seed 1005 は音声ありでも寄る既知の seed) |

分かったこと:

- 画像だけでも 7.25 秒 1 本は音声ありと同じ速さ・同じ構図で作れる。音は場面の記述に従う(白背景・無音の場面なら無音)。
- **背景は文で書く**。空プロンプトだと参照の白背景に場面を作る。既定の一文に「background」を足しても同 seed で画は変わらなかった(戻した)。
- 長い 1 本(14.37s)と複数本は、音声の手がかりが無い分だけ seed の構図ずれが出やすい。汎用の既定は 7.25 秒 1 本。複数本の一貫性は
  未解決(seed を揃える、前の本の最後のコマを次の先頭に使う、のどちらかが次の候補)。
- `pins` の端点画像は `cover_crop` でキャンバスに切るため、正方形の参照 + 16:9 では頭が落ちる(ref_crop と同じ問題)。pins を汎用で使うなら
  端点は切らずに収める(余白)方式に変える必要がある。

### 複数枚の参照(2026-12-09 夜)

参照画像を 1 枚か複数枚で受ける(API の `image` を複数ファイルに。順に `<Picture 1>`, `<Picture 2>`, …、端点固定 pins の画像は 1 枚目)。
平文を包むときは `<Subject N> is the subject shown in <Picture N>` と retention_analysis を枚数分並べ、既定の [Shot 1] は全員を列挙する
(`default_ref_shot(n)`)。ショットサイズの補助(shot)は `<Subject 1>` 向けの文なので 1 枚のときだけ。engine は参照リストを枚数分、
backend は native / gateway とも asset を枚数分にした。1 枚のときの出力は変更前と mp4 がバイト単位で一致(回帰なし)。

実測(768×448、seed 1004、参照 = アニメ調の女性 1024² + 黄色いパーカーの男性 768×1024、`data/bench-20261209/multiref/`):

| 入力 | 初回 / 定常 | text_encode(初回 / キャッシュ後) | denoise | peak | 画 |
|---|---|---|---|---|---|
| 2 枚、平文「2 人が白背景で並んで手を振る」、7.25s | 10.4s / **7.6s** | 1.2s / 0.01s | 5.6s | 24.8 / 22.7GB | 2 人とも全身で手を振り、見た目を保つ。白背景は中央の板になり左右が暗い |
| 2 枚、空プロンプト、7.25s | 12.6s | 1.7s | 5.6s | 24.8GB | 2 人が並び見た目を保つ。背景は公園を作る(空プロンプトの既知の挙動) |
| 2 枚 + 音声、「<Subject 1> が話し <Subject 2> が聞く」 | 9.4s | 1.4s | 5.9s | 22.8GB | 女性の口が動き男性は聞く。背景は白の中央 + 暗い左右 |
| 1 枚、平文(回帰) | 9.3s | | 5.0s | 24.8GB | 変更前と同一 |

- 2 枚目のコストは denoise +0.4s(参照トークン分)、VRAM +0.2GB、符号化は初回 +0.5s でキャッシュ後は同じ。3 枚以上も同じ割合で増える見込み(未実測)。
- 2 枚で「白背景」と書いても左右が暗く、参照の縦長を 16:9 に置いた形になる。背景を保ちたいときは 1 枚のときと同じく背景を文で書く
  (「plain white background」だけでは板になる)。構図は本体の判断で、1 枚の「全身を保つ」検証はそのまま当てはまらない。

### fl2va(最初・最後のコマ → 動画、2026-12-09 夜)

t2va と同じ base(ck-w4a8)+ fl2v 4step LoRA の常駐で、公式の fl2va ブロック列をそのまま回す(`engine.generate_fl2va`: ResizeStep →
FL2VATextEncoderStep(端点は視覚塔を通る)→ KeyframeVaeEncoderStep(video VAE は符号化の窓だけ GPU へ)→ PrepareLayout → PrepareConditionLatents →
PrepareLatents → FL2VAPrepareLatents → timesteps → Denoise → AfterDenoise → Sol)。最初のコマだけ(i2va)、最後だけ、両方のどれでも可。
API は `mode=fl2va` に `image`(最初)と `last_image`(最後)、`seconds`、`keyframe_fit`。backend は native / gateway(i2v / flf2v)の両方。

**端点画像の合わせ方(`keyframe_fit`、既定 pad)**: 公式の ResizeStep は最初のコマをキャンバスへ引き伸ばし、最後のコマを cover で切る。
形を固定している本エンジンでは正方形の画が 16:9 に歪む(stretch の実測: 体が横に太る)か頭が落ちる(cover)ので、既定は「全体を収めて余白は
画像を引き伸ばしてぼかした色で埋める」(pad、r-n-v 15.20 の余白と同じ考え)。pins の端点(`cover_crop`)もこの方式に揃えるべき(未対応)。

実測(768×448、7.25 秒、seed 1004、評価 4 回、`data/bench-20261209/fl2va/`):

| 入力 | 定常 | denoise | 画 |
|---|---|---|---|
| 最初だけ(白背景の全身画)+「白背景で手を振る」 | 13.1s(初回 15.4s) | 10.3s | 1 コマ目のあと室内の場面に切り替わり顔アップへ。「1 ショット・切り替え無し・同じ場所・全身」と書いても室内(seed 1004)/ 庭と犬(seed 1005)を作る |
| 最初 = 最後(同じ画、ループ) | 14.1s | 10.9s | **全身・白背景を保って手を振る** |
| 最初 = 女性、最後 = 男性、「女性が左へ去り男性が右から入る」 | 14.1s | 10.9s | **狙いどおり**(女性が歩いて去り、黄色いパーカーの男性が入って中央で止まる) |
| 最後だけ、「左から歩いて入り中央で止まる」 | 13.3s | 10.4s | 室内から始まり、最後のコマで指定の画に着く |
| 最初だけ、stretch | 13.4s | 10.5s | 体が横に太る(歪み) |
| t2va 回帰(352×640・5s) | 7.0s | 4.1s | 変化なし |

分かったこと:

- fl2va の時間は 7.25 秒・768×448 で 13〜14 秒(denoise 2.6s/評価 × 4)。ref2va(評価 2 回、7.2s)の約 2 倍で、評価回数の差がそのまま。
- **最初のコマだけ(i2va)で白背景の静止画を渡すと、2 コマ目から場面を作る**。文で禁じても効かない(2 seed)。白背景を「背景なし」と読む
  ref2va の空プロンプトと同じ性質で、fl2v LoRA はさらに場面を作る方向が強い。構図を保ちたいなら最後のコマも渡す(同じ画でループ)か、
  背景のある画を渡す。実写・背景ありの画では未検証。
- 最初と最後が別の画のときの「間を作る」能力は高く、人物の入れ替わりが自然に出た。これが fl2va の本来の使い道。

### t2va / fl2va の数珠つなぎ(2026-12-09 夜)

t2va / fl2va の `seconds` が 1 本の上限 14.37 秒を超えたら、`clip_seconds`(既定 7.25)以内の本に等分し、前の本の最後のコマ(ffmpeg で取り出す
`workflow.last_frame`)を次の本の最初のコマにして fl2va で続ける(`workflow.run_chain_job`。合計 120 秒まで、seed は本ごとに +1、
最後の本には `last_image` があればそれを与える)。音は本ごとに H3 が作るので継ぎ目で切り替わる。1 本の上限以内は従来どおり 1 本。

実測(seed 1004、評価 4 回、`data/bench-20261209/chain/`):

| 入力 | 本 | 各本 | 全体 | 画 |
|---|---|---|---|---|
| t2va 640×352 20 秒「猫が庭の小道を歩く」 | 6.67s × 3 | 8.9 / 8.6 / 8.5s | 26.7s(出力 21.9s) | **猫も庭も 3 本を通して保たれ、継ぎ目は自然**。本ごとに「歩いて止まる」を繰り返す |
| fl2va 768×448 20 秒、最初 = 女性、最後 = 男性、「女性が振って去り男性が入る」 | 6.67s × 3 | 15.0 / 13.2 / 14.2s | 42.9s | 1 本目で入れ替わりが完了し(文が本ごとに繰り返されるため)、2 本目に別の黒髪の女性が現れて 3 本目まで居る |
| t2va 640×352 10 秒(1 本) | 10.0s | 12.9s | 12.9s | 級 72 の 1 本 |

分かったこと:

- 前の本の最後のコマで続けると、背景と被写体は保たれる(ref2va の独立チャンクで seed によって構図が揃わなかった問題の答えになる)。
- **文は本ごとに同じものが渡る**ので、「A が去って B が入る」のような一度きりの出来事を書くと各本で繰り返そうとして人物が増える。
  数珠つなぎでは「続いている状態」を書く(猫が歩く、雨が降る)か、本ごとの文(未対応。API で文の配列を受ける拡張が要る)を使う。
- 時間は本の和 + 最後のコマ取り出し(0.1s 未満)。fl2va の本は評価 4 回で 1 本 13〜15 秒、t2va は 8.5〜9 秒(640×352)。

### 本ごとの文(2026-12-09 夜)

数珠つなぎの本ごとに文を変えられるようにした。API は `prompts` を複数回指定(本数 = 文の数、`seconds` を等分、各本 2.3〜14.37 秒。
`prompt` は無視)。UI は本文を空行で区切ると `prompts` として送る。`prompt.txt` には本ごとの文を `----` で区切って残す。

実測(seed 1004、評価 4 回、`data/bench-20261209/chain/P-*`):

| 入力 | 本 | 全体 | 画 |
|---|---|---|---|
| fl2va 768×448 20 秒、最初 = 女性、最後 = 男性、3 文「振る」「左へ去って空になる」「男性が右から入る」 | 6.67s × 3(15.1 / 13.4 / 14.2s) | 43.3s | **文どおりに進む**(振る → 去って空 → 男性が入って止まる)。1 本目は白背景の最初のコマだけなので室内を作る(i2va の既知の性質) |
| t2va 640×352 14 秒、2 文「猫が歩く」「止まって蝶を見上げる」 | 7.0s × 2(8.9 / 8.7s) | 18.1s | 1 本目は歩き、2 本目で立ち止まって見上げる。庭と猫は保たれる |
| t2va 40 秒を 2 文 | — | — | 本ごと 20 秒は上限超えで 400(`本ごとの長さ 20.00s は 2.3〜14.37s に`) |

一度きりの出来事の連なりは、同じ文を繰り返す数珠つなぎでは人物が増えたが(前節)、本ごとの文にすると狙いどおりになった。
最初のコマが白背景の静止画のときに 1 本目が場面を作る件は、最初のコマにも背景のある画を使うか、1 本目に最後のコマを与える(未対応)で避ける。

### pins の端点を pad に、実写・風景の検証(2026-12-09 夜)

pins の端点画像の `cover_crop`(中央で切る。正方形の参照を 16:9 で使うと頭が落ちる)を `fit_keyframe(..., "pad")` に揃えた。
固定したコマ自体は正しく出る(`verify/lasts.png`: 最後のコマ = 端点画像、全身・白背景)。

実写・風景(768×448、7.25 秒、seed 1004、`data/bench-20261209/verify/`):

| 入力 | モード | 全体 | 画 |
|---|---|---|---|
| 実写のスミレの接写 | ref2va(画像のみ) | 10.0s | 花と葉が風で揺れる。実写の質感を保つ |
| 同 | fl2va(最初だけ) | 13.6s | 寄りながら揺れる。pad の余白(ぼかし)が両脇に残る(縦長の写真を 16:9 に収めたため) |
| 渓谷の風景(H3-Image 生成) | fl2va(最初だけ) | 13.6s | 右へパン、霧が流れる。被写体が無生物・風景でも問題なし |
| 実写の女性(白背景) | ref2va(画像のみ) | 9.3s | 笑って首をかしげ、手を上げる。実写らしさを保つ |
| 実写の女性(室内) | fl2va(最初だけ) | 13.7s | 髪をかき上げる。室内の背景を保つ |

複数本(20 秒 = 6.67s × 3)での構図の持ち:

| 参照 | pins | 画 |
|---|---|---|
| アニメの全身画・白背景 | ends(14.37s × 2 本)/ all(seed 1004)/ all(seed 2000) | **2 本目以降が顔アップへ流れる**。pins があると固定したコマの上に流れた画が重なって二重像になる。seed を変えても同じ |
| 実写の女性・室内 | なし / all | **3 本とも安定**(pins の有無で差なし) |

分かったこと:

- 2 本目以降の流れの原因は seed ではなく **白背景の参照**。H3 は白背景を「背景なし」と読んで場面を作る(fl2va の i2va、ref2va の空プロンプトと同じ性質)。
  背景のある参照なら複数本でも安定する。pins はこれを抑えられず、白背景では二重像を増やす。
- 使い方の指針: 参照には背景のある画を使う。白背景の全身画は 1 本(7.25 秒)までにするか、fl2va で最後のコマも与える。
  これはエンジンで直す問題ではなく使い方の問題として README に書く。
- 実写・無生物・風景はアニメ人物と同じ時間で問題なく動く。

### 画質の段(2026-12-09 夜)

API に `quality`(fast / high)を足した(`config.QUALITY`)。段が決めるのは評価回数(steps)と x264 の CRF の 2 つ。`steps` を渡せばそちらが優先。
公式 VAE での復号は、常駐は増えないがデコードの窓のピークが増えるので未実測のまま段に入れていない(Sol の出力は light VAE 並み、
線の締まりは評価回数の方が効く)。gateway backend では CRF は movie-server に相当する引数が無く無視される。

| 段 | ref2va | t2va / fl2va | CRF |
|---|---|---|---|
| fast(既定) | 3 step = 評価 2 回 | 5 step = 評価 4 回 | 23 |
| high | 5 step = 評価 4 回 | 7 step = 評価 6 回 | 16 |

実測(768×448、7.25 秒、seed 1004、`data/bench-20261209/quality/`。実写の女性・室内):

| 入力 | 段 | 全体 | denoise | ピーク VRAM | ファイル |
|---|---|---|---|---|---|
| ref2va 画像のみ | fast | 10.9s(初回の decode 2.6s 込み。定常 9.3s) | 4.9s | 24.7GB | 0.55MB |
| | high | 11.9s | 9.9s | 22.4GB | 1.28MB |
| fl2va 最初だけ | fast | 13.5s | 10.5s | 24.8GB | 0.47MB |
| | high | 18.7s | 15.8s | 24.8GB | 1.27MB |
| ref2va アニメ全身画 | fast | 9.6s | 5.2s | 24.8GB | 0.27MB |
| | high | 14.4s | 10.4s | 24.8GB | 0.93MB |

- 画(`zoom-Q.png`、顔の拡大): high は髪の一本一本と目の縁が立ち、圧縮の濁りが消える。構図と動きは同じ。
- 時間は denoise が評価回数に比例(2.5〜2.6s/評価)。VRAM は変わらない。ファイルは 2.3〜3.4 倍。

### 1280 級の実測(2026-12-09 夜)

1280×704(16:9-1280、潜在 80×44 = 3520/コマ)は予算 `max_tokens` = 3520×52 ちょうどなので 7.25 秒の級だけ。1280×960(4:3)は 7.25 秒でも超える。
形の準備(`/api/prepare`)は Sol の実行体の作り直しで 5.3s(自動調整済みの形。初回は 40〜90s)、準備のピーク 28.8GB。

実測(seed 1004、7.25 秒、`data/bench-20261209/x1280/`):

| 入力 | 段 | 全体 | denoise(1 評価) | decode | mux | ピーク VRAM | ファイル |
|---|---|---|---|---|---|---|---|
| ref2va 画像のみ(実写・室内) | fast | 22.4s | 18.3s(9.1s) | 2.5s | 0.95s | 28.8GB | 0.94MB |
| | high | 41.2s | 37.1s(9.3s) | 2.6s | 0.96s | 28.8GB | 2.67MB |
| fl2va 最初だけ(同) | fast | 46.8s | 40.8s(10.2s) | 2.7s | 1.0s | 28.8GB | 1.17MB |
| | high | 67.5s | 61.7s(10.3s) | 2.6s | 1.0s | 28.8GB | 3.33MB |
| t2va(猫と庭) | fast | 43.4s | 38.9s(9.7s) | 2.6s | 1.0s | 28.8GB | 5.25MB |
| ref2va アニメ全身画 | fast | 24.2s | 19.1s(9.6s) | 2.6s | 1.1s | 28.8GB | 0.99MB |

- 768×448 → 1280×704 で潜在は 2.62 倍、1 評価の時間は 2.6s → 9.1〜10.3s の 3.5〜4 倍(注意の二乗の分)。decode は 1.0s → 2.6s、mux は 0.5s → 1.0s。
- ピーク 28.8GB は 32GB の中に収まるが余裕は 3GB。これより大きい形は予算で拒否される。
- 実用の目安: 1280 は ref2va fast の 22 秒 / high の 41 秒が現実的。fl2va / t2va の 1280 は fast でも 45 秒前後で、768 の 3.5 倍。
- 予算超えの指定(1280×960、1280×704 × 10 秒、1024×576 × 14.37 秒)は、投入後にジョブが failed になっていたのを投入前の 400 にした
  (`api.create_job` で `check_shape`。数珠つなぎは本ごとの長さで検査する)。

### GUI を最新の API に合わせた(2026-12-09 夜)

- 入力欄が 340px 固定の列にあふれて右の動画と重なっていた(`.row` が折り返さず、入力の幅が固定)。列を `minmax(320px, 440px) / minmax(0, 1fr)` に、
  860px 以下は 1 列に、`.row` を折り返し、入力は幅 100% に。800px・携帯幅で重なり無しを確認。
- 欄を「共通 / fl2va / ref2va」の fieldset に分け、モードで切り替える。送信は見えている欄だけを組み立てる(`buildForm`)。
- 足した項目: 1 本の上限(`clip_seconds`)、hqdn3d を共通に、本の割り方の見込み(API と同じ規則で「n 本 × 各 x s」を表示、上限・下限超えは警告)、
  結果 mp4 の保存リンクと `data/<job>/result.mp4` の場所、画角を選んだときは 1 本の上限をその形の級に合わせる(長さは数珠つなぎで賄う)。
- 画面経由で ref2va(画像のみ)/ fl2va(最初 + 最後、cover)/ t2va(空行区切りの 2 文 → 2 本)の投入を確認。

### 量子化キャッシュの setup を同梱(2026-12-09 夜)

`scripts/setup_caches.py`(check / all / te / ref / base)。movie-server に依存せず 3 つのキャッシュを作る。te は transformers の bnb NF4 読み込みを
51 層の config で行って `save_pretrained`、ref は `quant.load_pruned_ref_fresh` → `save_pruned_ref_cache`(`apply_env_defaults` で QKV を W4A8 に残す設定を
エンジンと揃える)、base は movie-server の `convert_kijai_w4a8.py` の移植。一時ディレクトリに書いてから rename。
検証: 一時的な置き場に 3 つを作り、movie-server 製の既存キャッシュと突き合わせて全テンソルがビット一致(ref 1387、te 2334、base 1537)、
base はエンジンの `load_pruned_ref_from_cache` で読めた。時間は ref 35s(量子化 20s)、te 39s(読み込み 26s、GPU 17.5GB)、base 2 分(DL 込み)。

### 起動のピーク VRAM を 35.8 → 22.7GB に(2026-12-09 夜)

読み込み順が VAE → TE → ref → base → Sol だったため、Sol の初回構築(fp32 本体 6.5GB + bf16 実行体 + 暖機の作業領域、一時 +15.7GB)が
base 20GB の上に乗り、起動のピークが PyTorch 35.8GB(nvidia-smi 約 38GB)。96GB の機械では露見しなかったが 32GB では起動で溢れる。
TE の bnb 読み込みも一時 +17.5GB(読み込み後は diet + stream で 0.34GB)。どちらも「その時点の常駐」に足されるので、常駐が無いうちに
TE → Sol(VAE は CPU のまま、config だけ使う)→ VAE(乗せてすぐ park)→ ref → base の順にし、TE 読み込み後に `empty_cache`。

| 順 | PyTorch ピーク | nvidia-smi(読み込み中の最大) |
|---|---|---|
| 旧: VAE → TE → ref → base → Sol | 35.8GB | 約 38GB |
| VAE → Sol → TE → ref → base | 31.1GB(TE 読み込みが Sol 13.7GB の上に乗る) | 32.5GB |
| TE → Sol → VAE → ref → base | 27.9GB(ref 読み込みが VAE 5.8GB の上に乗る) | — |
| **TE → Sol → VAE(即 park)→ ref → base** | **22.7GB(= 常駐。一時ピークなし)** | **24.6GB** |

起動時間は 52s で変わらず(Sol 7.5s、TE 19.6s、ref 9.3s、base 12.1s)。暖機(ref2va + t2va)のピークは変わらず encode_window 26.8GB、
nvidia-smi では 30.7GB(PyTorch 外が約 4GB: CUDA コンテキスト、Sol / sage のカーネル、cuBLAS 作業領域)。
GPU 全体の使用量(nvidia-smi。この機械の GPU 0 には他プロセスの 2,022MiB が常に乗っているので差し引く。エンジンのログは 1e9 の GB、
nvidia-smi は MiB なので GiB に揃える):

| 局面 | PyTorch 確保(ログ) | GPU 全体(エンジン分、GiB) | 32GB 級(31.8GiB)に |
|---|---|---|---|
| 起動ピーク | 22.7GB = 21.2GiB | 22.1GiB | 収まる |
| 768 級の生成(暖機 ref2va の encode_window) | 26.8GB = 25.0GiB | 28.0GiB | 収まる(余裕 3.8GiB) |
| 704×1280 t2va 6.67s | 28.8GB = 26.8GiB | 32.8GiB(35,622MiB − 2,022) | 高水位では超えるが、下記の内訳と模擬で「収まる見込み」に訂正 |

**6GiB の内訳(同夜に実測)**: 各相の `max_memory_reserved` も記録するようにして(`phase_reserved_gb`)704×1280 t2va を測ると、
確保量(allocated)26.8GiB に対し reserved の高水位 33.3GiB、nvidia-smi のプロセス使用量 34.0GiB。つまり差 6GiB のうち 6.5GiB は
**PyTorch の確保器が持つ「確保済みで未使用」のキャッシュ**で、確保器の外(CUDA コンテキスト、Sol / sage / cutlass のカーネル)は 0.8GiB だけ。
このキャッシュは上限に当たれば確保器が自分で返してから再試行するので、nvidia-smi の高水位は「必要量」ではない。

**32GB 級の模擬**: `H3FAST_VRAM_CAP_GIB=30`(`torch.cuda.set_per_process_memory_fraction` で PyTorch の確保量を 30GiB に制限。
確保器の外の約 1GiB と表示用を見込んで実機の 31.8GiB より小さく)で起動 → 暖機 → 448×768 → 704×1280 を通した:

| 局面(cap 30GiB) | 確保量ピーク | reserved 高水位 | nvidia-smi プロセス | 時間 |
|---|---|---|---|---|
| 起動 + 暖機 | 21.2GiB(変わらず) | — | — | 変わらず |
| 448×768 t2va 6.67s | 20.6GiB | 26.4GiB | 27.2GiB | 14.3s(cap 無し 13〜14s) |
| 704×1280 t2va 6.67s | 26.8GiB | 29.5GiB | 28.7GiB | 48.7s(cap 無し 46.8s) |

OOM なし、速度の損も無し(キャッシュの返却が 1〜2 秒)。したがって **1280×704 も 32GB 級に入る見込み**(必要量 ≈ 確保量 26.8 + 確保器の外 1 + 余白)。
上の表の「収まらない」は nvidia-smi の高水位を必要量と読み違えたもので、取り消す。32GB の実機での確認は引き続き未。


### ref2va の既定 LoRA を 8step v1.1 → v1.0 に(2026-12-11)

story-studio の会話カット(1024×768、10 秒、vocal_lock)で、8step v1.1 は 6 seed 中 3 でアニメ調のカットが 2〜4 秒から暗くなり
(明るさ 160 → 85〜98)、後ろ姿の人に半透明の正面像が重なった。評価 3 回でも直らない。v1.0 では 4 seed とも出ず、構図(膝上・3 人)も
保つ。同じエンジンで LoRA だけ替えて消えるので原因は LoRA の版。再現手順と表は `~/story-studio/docs/h3fast-repro-20261211.md` §6
(xl ブランチで実施)。`8step` のファイルを v1.0 に、v1.1 は `H3FAST_LORA_REF=8step-v1.1` で残す。12-09 の v1.1 採用は 4step との
比較で、v1.0 とは比べていなかった。
