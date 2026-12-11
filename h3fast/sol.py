# Copyright 2026 YUZUKI (animede)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""h3-fast-server: Sol-H3-VAE アダプタ(高速エンジンの事前構築、固定長、uint8 出力、fp32 本体の退避)。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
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


# H3_SOL_SHARE_WEIGHTS=1 (2026-12-09, fast エンジン用): 最初の実行体を構築したら、本体の attention/FF の重みの .data を
# 実行体が持つ bf16 テンソルへ差し替えて GPU に常駐させる(fp32 6.5GB の本体は捨てる。残る本体固有分は 0.03GB)。
# 以後の形違いの再構築は本体の転送もコピーもなしで作業領域だけ作る(ピーク 31.2 → 約 24GB、再構築 1.0〜1.4s)。
# 本体の forward(参照エンジン経路)はこの後は使えないので、形は固定プロファイルの範囲に限ること。
H3_SOL_SHARE_WEIGHTS = os.environ.get("H3_SOL_SHARE_WEIGHTS", "0").strip() == "1"


# H3_DECODE_VAE=light (2026-10-05, probe, 既定なし=標準 VAE): decode 専用コピーの video VAE を
# LynnReal の蒸留版 light VAE (`stdstu123/LynnReal-Onmi-light-vae`: encoder は H3 公式と同一、
# decoder だけ 36→26 層。latent の channel/mean/std/圧縮率は公式と同一) に差し替える。
# **encode 側・標準の `pipe.vae` は触らない**。`H3_DECODE_STREAM`/`H3_DECODE_DEVICE` の decode
# 分離経路 (`_decode_ref2va_deferred`) だけが対象で、インライン decode には効かない。
# 値は "light" (既定 repo) か、HF repo id / ローカルディレクトリ。再現 (同一 latent でも RGB は
# 標準 VAE と一致しない: LICENSE は minimax-h3-community = H3 本体と同じ地域制限あり)。
def _limit_quack_autotune_clones() -> None:
    """quack の自動調整(初めての形のときだけ走る)は、L2 を冷やすために GEMM の入力を最低 4 組複製する
    (quack/bench/bench_utils.py `_pick_l2_rotate_count`、min_buffers=4。空きメモリの判定は下限 4 に負ける)。
    Sol の大きい形では 1 組が数 GB(M×inter の bf16)なので、これが初回構築のピーク(定常 +50KB/トークン)の正体。
    H3FAST_AUTOTUNE_CLONES(既定 1)に抑える。1 組でも L2(126MB)より十分大きいので冷えた条件の計測にはなる。"""
    n = int(os.getenv("H3FAST_AUTOTUNE_CLONES", "1") or 0)
    if n <= 0:
        return
    try:
        import quack.autotuner as qa
    except ImportError:
        return
    if getattr(qa, "_h3fast_clones", None) == n:
        return
    orig = qa._pick_l2_rotate_count

    def pick(args, kwargs, *a, **k):
        return min(n, orig(args, kwargs, *a, **k))

    qa._pick_l2_rotate_count = pick
    qa._h3fast_clones = n
    logger.info("quack autotune: 入力の複製を %d 組に制限(H3FAST_AUTOTUNE_CLONES)", n)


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
            _limit_quack_autotune_clones()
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
        self._weights_shared = False
        if H3_SOL_ENGINE == "fast" and H3_SOL_SHARE_WEIGHTS and self._dec._engines:
            self._share_engine_weights()
        elif H3_SOL_ENGINE == "fast" and H3_SOL_REF_OFFLOAD and self._dec._engines:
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
        pad_t = self._pad_t_for(T)
        if H3_SOL_ENGINE == "fast" and pad_t and T > pad_t:
            # 固定長より長いクリップ(長文で 7.29s 超)は新しい形の JIT(30s 超)を踏まないよう参照エンジンで復号する。
            logger.info("Sol: T=%d > pad_t=%d -> ref engine for this clip", T, pad_t)
            return z, -1
        if pad_t > T:
            full = (T // 5) * 5
            last_block = z[:, full - 5:full] if full >= 5 else z[:, :T]
            reps = -(-(pad_t - T) // last_block.shape[1])
            pad = last_block.repeat(1, reps, 1, 1, 1)[:, : pad_t - T]
            z = torch.cat([z, pad], dim=1).contiguous()
            return z, self._frames_of(T)
        return z, None

    def _pad_t_for(self, T: int) -> int:
        """潜在 T 個のクリップを詰める固定長。`pad_classes`(h3fast の長さの級、昇順)があれば T 以上の最小の級、
        無ければ H3_SOL_PAD_T(単一の固定長、移植元の挙動)。級に収まらなければ 0(= 詰めない)。"""
        classes = getattr(self, "pad_classes", None)
        if classes:
            for c in classes:
                if c >= T:
                    return c
            return 0
        return H3_SOL_PAD_T

    # ---- 作業領域の解放と再確保(vram_timeshare): denoise の間は Sol のバッファ(352×640 で 4.6GB、1024 で 12GB)を持たない ----
    _WS_ATTRS = ("z_in", "x", "h", "qkv", "qo", "obuf", "ybuf", "abuf", "hsplit", "G", "kp", "vp", "kgp", "vgp")

    def release_workspace(self) -> float:
        """常駐の実行体のバッファを解放する(重み・幾何テーブル・カーネルは残す)。再確保は torch.zeros だけ(数十 ms)。"""
        t0 = time.time(); freed = 0
        for eng in self._dec._engines.values():
            if getattr(eng, "_ws_spec", None):
                continue
            spec = {}
            for name in self._WS_ATTRS:
                t = getattr(eng, name, None)
                if isinstance(t, torch.Tensor):
                    spec[name] = (tuple(t.shape), t.dtype); freed += t.numel() * t.element_size(); setattr(eng, name, None)
            eng._hln = None; eng._zt = None   # _step が None なら作り直す(NonCausalFast3)
            eng._ws_spec = spec
        if freed:
            torch.cuda.synchronize(self._device); torch.cuda.empty_cache()
            logger.debug("Sol: workspace released (%.2f GB, %.3fs)", freed / 1e9, time.time() - t0)
        return freed / 1e9

    def acquire_workspace(self) -> float:
        t0 = time.time()
        for eng in self._dec._engines.values():
            spec = getattr(eng, "_ws_spec", None)
            if not spec:
                continue
            for name, (shape, dtype) in spec.items():
                setattr(eng, name, torch.zeros(shape, dtype=dtype, device=self._device))
            eng._ws_spec = None
        return time.time() - t0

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

    def _share_engine_weights(self) -> None:
        """本体(fp32 6.5GB)の attention/FF の重みを、構築済み実行体の bf16 テンソルへ差し替える(H3_SOL_SHARE_WEIGHTS=1)。
        NonCausalFast の構築は `.detach().to(BF16).contiguous()` で重みを取るので、差し替え後は同じテンソルが返り
        コピーも転送も起きない。w1/b1 は実行体側が interleave(gate/up 交互)した並びなので、本体にもその並びを持たせ、
        kernels._interleave をそのテンソルだけ素通りさせる。出力は fp32 本体から構築したときとビット一致
        (scripts/probe_sol_rebuild.py、2026-12-09)。本体の forward はこの後は使えない(_run は例外)。"""
        from sol_h3_vae import fast_base, kernels

        eng = next(iter(self._dec._engines.values()))
        model = self._dec.model
        a0 = torch.cuda.memory_allocated(self._device)
        shared_interleaved = getattr(kernels, "_h3fast_interleaved_ptrs", None)
        if shared_interleaved is None:
            shared_interleaved = kernels._h3fast_interleaved_ptrs = set()
            _orig = kernels._interleave

            def _interleave_passthrough(w):
                if w.is_cuda and w.data_ptr() in kernels._h3fast_interleaved_ptrs:
                    return w.contiguous()
                return _orig(w)

            kernels._interleave = _interleave_passthrough
            fast_base._interleave = _interleave_passthrough  # from-import 済みの参照も差し替える
        for blk, lw in zip(model.blocks, eng.lw):
            blk.attn.to_qkv.weight.data = lw["wqkv"]; blk.attn.to_qkv.bias.data = lw["bqkv"]
            blk.attn.to_out.weight.data = lw["wo"]; blk.attn.to_out.bias.data = lw["bo"]
            blk.ff.w2.weight.data = lw["w2"]; blk.ff.w2.bias.data = lw["b2"]
            blk.ff.w1.weight.data = lw["w1"]; blk.ff.w1.bias.data = lw["b1"]
            shared_interleaved.add(lw["w1"].data_ptr()); shared_interleaved.add(lw["b1"].data_ptr())
        torch.cuda.synchronize(self._device)
        torch.cuda.empty_cache()
        self._weights_shared = True
        logger.info("Sol: model block weights now share the fast engine's bf16 tensors (GPU allocated %.2f -> %.2f GB); "
                    "rebuilds need no transfer", a0 / 1e9, torch.cuda.memory_allocated(self._device) / 1e9)

    def _run(self, z):
        if getattr(self, "_weights_shared", False):
            raise RuntimeError("Sol: 参照エンジン経路は H3_SOL_SHARE_WEIGHTS=1 では使えない(本体の重みは実行体の並びに差し替え済み)。"
                               "形は固定プロファイルの範囲(T<=H3_SOL_PAD_T、構築済みの H,W)に限る")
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
