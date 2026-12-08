"""h3-fast-engine: Sol-H3-VAE アダプタ(高速エンジンの事前構築、固定長、uint8 出力、fp32 本体の退避)。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
2026-12-08 時点の版から取り出し、固定プロファイル向けに環境変数の既定を整理する。"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_ID = "MiniMaxAI/MiniMax-H3"


H3_DECODE_VAE = os.environ.get("H3_DECODE_VAE", "").strip()


H3_SOL_UINT8 = os.environ.get("H3_SOL_UINT8", "0").strip() == "1"


H3_SOL_ENGINE = os.environ.get("H3_SOL_ENGINE", "ref").strip().lower()


H3_SOL_MAX_ENGINES = max(1, int(os.environ.get("H3_SOL_MAX_ENGINES", "2").strip() or "2"))


H3_SOL_CUDA_GRAPH = os.environ.get("H3_SOL_CUDA_GRAPH", "0").strip() == "1"


H3_SOL_PAD_T = int(os.environ.get("H3_SOL_PAD_T", "0").strip() or "0")


H3_SOL_PREWARM = os.environ.get("H3_SOL_PREWARM", "").strip()


H3_SOL_REF_OFFLOAD = os.environ.get("H3_SOL_REF_OFFLOAD", "0").strip() == "1"


H3_SOL_REF_BF16 = os.environ.get("H3_SOL_REF_BF16", "0").strip() == "1"


H3_SOL_DECODE_PARK = os.environ.get("H3_SOL_DECODE_PARK", "0").strip() == "1"


# H3_DECODE_VAE=light (2026-10-05, probe, 既定なし=標準 VAE): decode 専用コピーの video VAE を
# LynnReal の蒸留版 light VAE (`stdstu123/LynnReal-Onmi-light-vae`: encoder は H3 公式と同一、
# decoder だけ 36→26 層。latent の channel/mean/std/圧縮率は公式と同一) に差し替える。
# **encode 側・標準の `pipe.vae` は触らない**。`H3_DECODE_STREAM`/`H3_DECODE_DEVICE` の decode
# 分離経路 (`_decode_ref2va_deferred`) だけが対象で、インライン decode には効かない。
# 値は "light" (既定 repo) か、HF repo id / ローカルディレクトリ。再現 (同一 latent でも RGB は
# 標準 VAE と一致しない: LICENSE は minimax-h3-community = H3 本体と同じ地域制限あり)。
class _SolDecodeVAE:
    """`H3_DECODE_VAE=sol` 用: Sol-H3-VAE を標準 VAE の decode 窓口(`.config` / `.decode(x, return_dict=False)`)
    に見せる薄いアダプタ。`x` は deferred 経路が渡す非正規化潜在 (1,24,T,H,W)。内部で再正規化して
    (1,T,24,H,W) に並べ替え、Sol の出力 (1,3,F,H,W) fp32 を fp16 で返す。"""

    def __init__(self, vae_config, device):
        import sys as _sys

        from huggingface_hub import snapshot_download

        repo = snapshot_download("Efficient-Large-Model/Sol-H3-VAE")
        if f"{repo}/code" not in _sys.path:
            _sys.path.insert(0, f"{repo}/code")
        from sol_h3_vae import SolH3VAEDecoder

        snap = snapshot_download(MODEL_ID, allow_patterns=["vae/config.json"])
        self.config = vae_config
        self._dec = SolH3VAEDecoder(f"{snap}/vae/config.json", f"{repo}/sol_h3_vae.safetensors",
                                    engine=H3_SOL_ENGINE, device=device, max_engines=H3_SOL_MAX_ENGINES)
        if H3_SOL_ENGINE == "fast":
            # 形 (T,H,W) ごとの実行体。CUDA Graph は速度が変わらず(2026-12-06 実測)メモリを握るので既定 OFF。
            # 保持数を超えたら古いものから捨てる(再構築 0.2〜0.8s、初回のみ JIT 込み ~2.5s)。
            from sol_h3_vae.fast import NonCausalFast3

            dec = self._dec

            def _get(T, H, W):
                key = (T, H, W)
                if key in dec._engines:
                    dec._engines.move_to_end(key)
                    return dec._engines[key]
                t0 = time.time()
                while len(dec._engines) >= dec.max_engines:
                    dec._engines.popitem(last=False)
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                dec._engines[key] = NonCausalFast3(dec.model, T, H, W, cuda_graph=H3_SOL_CUDA_GRAPH)
                logger.info("Sol fast engine built for (T,H,W)=%s in %.2fs (resident %d/%d)",
                            key, time.time() - t0, len(dec._engines), dec.max_engines)
                return dec._engines[key]

            dec._get = _get
        self._mean = torch.tensor(vae_config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self._std = torch.tensor(vae_config.latents_std, device=device).view(1, -1, 1, 1, 1)
        if H3_SOL_ENGINE == "fast" and H3_SOL_PREWARM:
            # 未知の形の初回構築は JIT 込みで 30s 超になりうる(2026-12-06 実測 T=37 で 33.7s)。会話中に
            # 踏まないよう、起動時に指定の形(T,H,W = 潜在の寸法)をダミー潜在で一度復号しておく。
            for spec in H3_SOL_PREWARM.split(","):
                try:
                    T, H, W = (int(v) for v in spec.strip().lower().split("x"))
                except ValueError:
                    logger.warning("H3_SOL_PREWARM の形式が不正: %r(例 52x36x20)", spec)
                    continue
                t0 = time.time()
                # 外側(起動時 preload)が inference_mode だと実行体の作業領域が inference tensor になり、後の
                # decode(no_grad)での in-place 更新が落ちる。inference_mode(False) で明示的に通常モードへ戻す。
                with torch.inference_mode(False), torch.no_grad():
                    self._dec._get(T, H, W)  # 構築(JIT 込み)はここだけで行う
                    self._dec.decode_rgb_uint8(torch.zeros(1, T, 24, H, W, device=device, dtype=torch.bfloat16))
                torch.cuda.synchronize(device)
                logger.info("Sol fast engine prewarmed (T,H,W)=(%d,%d,%d) in %.1fs", T, H, W, time.time() - t0)
        self._device = device
        self._ref_offloaded = False
        self._pinned = None
        if H3_SOL_ENGINE == "ref" and H3_SOL_REF_OFFLOAD:
            # 参照エンジン + 都度転送(2026-12-07、24GB 級向け、15.48): 本体(fp32 6.5GB)をピン留めのホストメモリに置き、
            # デコードのときだけ GPU へ非同期転送する。戻しは参照の差し替えだけ(書き戻しなし)。
            self._park_to_pinned()
            logger.info("Sol: ref engine model parked in pinned host memory (decode transfers it on demand)")
        if H3_SOL_ENGINE == "fast" and H3_SOL_REF_OFFLOAD and self._dec._engines:
            # fast 実行体は構築時に重みを bf16 で自前コピーし(lw / _A / _whead_bf)、推論では本体の重みを読まない。
            # 構築が済んだら fp32 本体(6.5GB)を CPU へ降ろし、本体が要る ref エンジン経路(_run)の時だけ戻す。
            a0 = torch.cuda.memory_allocated(device)
            self._dec.model.to("cpu")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            self._ref_offloaded = True
            logger.info("Sol: fp32 reference model offloaded to CPU after prewarm (GPU allocated %.2f -> %.2f GB)",
                        a0 / 1e9, torch.cuda.memory_allocated(device) / 1e9)

    @staticmethod
    def _frames_of(nlat: int) -> int:
        """潜在 nlat 個が何フレームになるか(1 ブロック = 5 潜在 = 17 フレーム、端数は 1+4(rest-1))。"""
        full, rest = divmod(nlat, 5)
        return 17 * full + (0 if rest == 0 else 1 + 4 * (rest - 1))

    def _normalize(self, x):
        """非正規化潜在 (1,24,T,H,W) → Sol 入力 (1,T,24,H,W)。H3_SOL_PAD_T>T なら末尾ブロックを複製して詰める
        (実行体の形を固定して再構築を避ける)。戻り値: (z, 実フレーム数 or None)。"""
        z = ((x.float() - self._mean) / self._std).permute(0, 2, 1, 3, 4).contiguous()
        T = z.shape[1]
        if H3_SOL_ENGINE == "fast" and H3_SOL_PAD_T and T > H3_SOL_PAD_T:
            # 固定長より長いクリップ(長文で 7.29s 超)は新しい形の JIT(30s 超)を踏まないよう参照エンジンで復号する。
            logger.info("Sol: T=%d > H3_SOL_PAD_T=%d -> ref engine for this clip", T, H3_SOL_PAD_T)
            return z, -1
        if H3_SOL_PAD_T > T:
            full = (T // 5) * 5
            last_block = z[:, full - 5:full] if full >= 5 else z[:, :T]
            reps = -(-(H3_SOL_PAD_T - T) // last_block.shape[1])
            pad = last_block.repeat(1, reps, 1, 1, 1)[:, : H3_SOL_PAD_T - T]
            z = torch.cat([z, pad], dim=1).contiguous()
            return z, self._frames_of(T)
        return z, None

    def to(self, device):
        return self

    def eval(self):
        return self

    def set_attention_backend(self, name):
        return None

    def _park_to_pinned(self) -> None:
        """本体の重み・バッファをピン留めのホストメモリへ(初回のみコピー、以後は参照の差し替えだけ)。"""
        model = self._dec.model
        if self._pinned is None:
            # H3_SOL_REF_BF16=1: パラメータを bf16 で持つ(6.5 → 3.2GB)。参照エンジンは autocast bf16 で計算するので行列積は
            # 同じ。バッファ(潜在の平均・標準偏差など、小さい)は fp32 のまま。
            # 入力埋め込み・出力射影・正規化は autocast を切って fp32 で計算するので fp32 のまま。bf16 にするのは
            # ブロック内の attention / FF の重み(容量の大半)だけ。
            def _to_bf16(name: str, t: torch.Tensor) -> bool:
                return H3_SOL_REF_BF16 and t.is_floating_point() and (".attn." in name or ".ff." in name)
            self._pinned = {
                name: (t.detach().to("cpu", torch.bfloat16) if _to_bf16(name, t) else t.detach().to("cpu")).pin_memory()
                for name, t in list(model.named_parameters()) + list(model.named_buffers())}
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            t.data = self._pinned[name]
        torch.cuda.empty_cache()
        self._ref_offloaded = True

    def _run(self, z):
        if not self._ref_offloaded:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self._dec.model(z.float()).float()
        if self._pinned is not None:
            # ピン留めから非同期転送 → 復号 → 参照をピン留め側へ戻す(GPU→CPU の書き戻しなし)。
            t0 = time.time()
            model = self._dec.model
            runner = getattr(self, "_runner", None)
            parked = False
            if H3_SOL_DECODE_PARK and runner is not None and runner._transformer_ref_loaded:
                # 24GB 級: 参照エンジンの作業領域が transformer 常駐では収まらないので、デコードの間だけ退避する
                # (pinned へのポインタ差し替え。復帰は ~0.4〜1s。decode と次の denoise の重ね合わせは止まる)。
                with runner._load_lock:
                    runner._free_transformer_ref()
                parked = True
            t_park = time.time()
            for name, t in list(model.named_parameters()) + list(model.named_buffers()):
                t.data = self._pinned[name].to(self._device, non_blocking=True)
            t1 = time.time()
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(z.float()).float()
            finally:
                for name, t in list(model.named_parameters()) + list(model.named_buffers()):
                    t.data = self._pinned[name]
                torch.cuda.empty_cache()
            t2 = time.time()
            if parked:
                with runner._load_lock:
                    runner._ensure_transformer_ref(None)
            logger.info("Sol: ref engine with pinned on-demand model (%.2fs: park %.2f / transfer issue %.2f / decode %.2f / restore %.2f)",
                        time.time() - t0, t_park - t0, t1 - t_park, t2 - t1, time.time() - t2)
            return out
        # H3_SOL_REF_OFFLOAD: ref エンジン経路の間だけ本体を GPU へ戻す(+6.5GB、転送 1〜2s)。
        t0 = time.time()
        self._dec.model.to(self._device)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self._dec.model(z.float()).float()
        finally:
            self._dec.model.to("cpu")
            torch.cuda.empty_cache()
        logger.info("Sol: ref engine ran with on-demand GPU model (%.2fs incl. transfer)", time.time() - t0)
        return out

    def _engine_ready(self, z) -> bool:
        """fast エンジンが「この形を構築済み」か。未構築の形は会話中に JIT(20〜30s、しかも autotune の CUDA Graph
        capture が同時実行の denoise を落とす: 2026-12-06 実害)を踏むので、構築は H3_SOL_PREWARM だけに限り、
        未構築の形は参照エンジンへ落とす。"""
        if H3_SOL_ENGINE != "fast":
            return not self._ref_offloaded  # 都度転送のときは _run(転送つき)を通す
        _, T, _, H, W = z.shape
        if (T, H, W) in self._dec._engines:
            return True
        logger.warning("Sol: shape (T,H,W)=(%d,%d,%d) is not prewarmed -> ref engine for this clip "
                       "(add it to H3_SOL_PREWARM)", T, H, W)
        return False

    def decode(self, x, return_dict=False):
        z, nf = self._normalize(x)
        out = self._run(z) if (nf == -1 or not self._engine_ready(z)) else self._dec.decode(z)
        if nf is not None and nf > 0:
            out = out[:, :, :nf]
        return (out.to(torch.float16),)

    def decode_uint8(self, x) -> "np.ndarray":
        """GPU 上で uint8 (F,H,W,3) まで作って CPU へ降ろす(H3_SOL_UINT8=1)。fp16 化・236MB 転送・
        CPU 側の逆正規化/clamp/round を省く。丸めは Sol 側の revert→clamp→×255→round。"""
        z, nf = self._normalize(x)
        if nf == -1 or not self._engine_ready(z):
            px = self._run(z)
            u8 = self._dec.processor.revert_tensor(px).clamp_(0, 1).mul_(255).round_().to(torch.uint8)[0].permute(1, 2, 3, 0)
        else:
            u8 = self._dec.decode_rgb_uint8(z)
            if nf is not None and nf > 0:
                u8 = u8[:nf]
        return u8.cpu().numpy()
