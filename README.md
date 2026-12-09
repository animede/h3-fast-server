# h3-fast-engine

MiniMax-H3 を「固定の形で全部常駐させ、1 本数秒で返す」ことだけに絞った動画生成エンジン(ワークフロー + API + MCP)。
MiniMax-H3 を 32GB に常駐させ、文章から映像 + 音声(t2va)を 352×640・7.25 秒で約 8 秒、参照画像 1 枚と音声から動画(ref2va、プロンプトは呼び出し側)を 7.29 秒クリップあたり約 4 秒で作る。形は 32 の倍数なら自由(768×448 で 12 秒、1024×576 で 24 秒、1024×768 で 35 秒、1280×704 で 43 秒)、長さは 14.37 秒まで。配信の標準サイズ(長辺 640 / 768 / 1024 / 1280 × 16:9・4:3・縦)はプリセット(`/api/presets`)で選び、書き出しで配信サイズに合わせる。

- 状態: **着手(2026-12-08)**。設計は [docs/design.md](docs/design.md)。
- 最初の対象 GPU: 32GB Blackwell(RTX 5090 / RTX PRO 系)。24GB 級・非 Blackwell は後。
- 出自: [Realtime_Narration_Video](https://github.com/animede/Realtime_Narration_Video) と
  [diffusers-movie-server](https://github.com/animede/diffusers-movie-server) で 2026-12 に実測した高速化
  (NVFP4、Sol-H3-VAE、先頭・末尾固定、埋め込みキャッシュ、ブロック compile)を、専用の常駐エンジンとして書き直したもの。

## ライセンス

Apache-2.0(NOTICE 参照)。モデルと重み(MiniMax-H3、Sol-H3-VAE、lightx2v の LoRA など)はそれぞれの条件に従い、
このリポジトリは再配布しない(初回起動で取得する)。
