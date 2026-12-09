# h3-fast-engine 設計(2026-12-08、着手時点)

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
   → 導入スクリプト(キャッシュは初回に作る)→ README 日英 → GitHub `animede/h3-fast-engine`(公開/非公開はユーザー確認)。

### 起動のしかた(この箱)

```
systemd-run --user --unit aivis-$(date +%s) -p OOMPolicy=continue --setenv=CUDA_VISIBLE_DEVICES=1 \
  -p WorkingDirectory=$HOME/AivisSpeech-Engine $HOME/AivisSpeech-Engine/.venv/bin/python run.py --use_gpu --port 10101
systemd-run --user --unit h3fast-demo-$(date +%s) -p OOMPolicy=continue --setenv=CUDA_VISIBLE_DEVICES=0 \
  -p WorkingDirectory=$HOME/h3-fast-engine -p StandardOutput=file:/tmp/claude-1000/h3fast-demo.log -p StandardError=file:/tmp/claude-1000/h3fast-demo.log \
  $HOME/h3-fast-engine/run_demo.sh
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

症状: r-n-v 由来の構成(h3-fast-engine の ref2va)では、全身の参照画像でも極端な顔アップ(目が画面を埋める)になる。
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

movie-server と同じ入力(768×448、公式プロンプト、seed 1004、1024² の全身画)で h3-fast-engine だけが 5/5 本で顔アップへ流れ、
step 数・vocal_lock・LoRA を変えても変わらなかった。差分は参照の扱い: 本エンジンは `crop_to_aspect` でキャンバスの縦横比に中央で
切ってから渡していた(r-n-v の「参照 = 顔」の前提)。16:9 では頭と足が落ち、モデルが欠けた顔を補って顔アップへ流れる。
切り出しを `ref_crop`(API の Form、UI のチェック、既定 off)に下げ、切らずに渡すと 4/4 本で全身を保った。
これまでの検証は 640×480 で、4:3 の切り出しでは全身が残っていたため見えなかった。実測の表は `docs/perf-comparison-techniques-2026-12.md` §5。
