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
| step | ref2va 3 step(評価 2 回、4 step 用 LoRA 強度 0.8)。t2va は 4 step(専用 LoRA が無い) |
| 量子化 | transformer_ref: NVFP4(Q/K/V は W4A8)。キャッシュは配布せず初回起動で作る(ライセンス確認後に再検討) |
| TE | Qwen3-VL 32B bnb-4bit・51 層、LM 層はピン留めホストから窓付きストリーム |
| デコード | Sol-H3-VAE 高速エンジン、形ごとに起動時に構築、fp32 本体は構築後に CPU へ |
| 書き出し | ffmpeg(x264 veryfast・CRF 16、hqdn3d を同じ符号化で) |

## 常駐(起動後は動かさない)

TE(窓付きストリーム、残留 ~1GB)/ transformer_ref NVFP4 ~13GB / video VAE エンコーダ + audio VAE(参照・端点・音声の符号化)/
Sol 実行体(352×640・固定長 52、~7.8GB)。目標ピーク: 26〜27GB(32GB 構成の実測 26.5GB)。

## 生成の 1 本(ref2va)

1. 参照画像をキャンバスの縦横比に切り出し(構図の保証)、埋め込み(プロンプト + 参照)はキャッシュ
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

1. **全身の参照が顔アップに寄る**(ref2va の口パク学習が顔中心。seed 次第で 6.86s の 8 seed 中 4、5.0s で 3、クリップ全体が寄る)。
   プロンプト(`framing` auto/medium/full)は蒸留経路(CFG なし)では効かない。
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
参照の縦横比切り出し、音声で分割するワークフロー。これらは「静止した人物が話す」用の誘導で、場面の生成ではカメラの動き・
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
- 残り: Sol の作り直しのピーク 31.2GB は 32GB に近すぎる(本体を bf16 で置く・denoise と重ねない、で 28GB 級へ)。
  画質の基準比較(movie-server 96GB・8 step・bf16 と同じプロンプト・seed)。fl2va。
