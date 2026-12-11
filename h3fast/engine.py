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
"""h3-fast-server の本体: 固定の形で全部を常駐させ、ref2va(参照画像 + 音声の固定)を 1 本数秒で返す。

移植元 diffusers-movie-server の generate_ref2va(docs/port-notes-generate_ref2va.txt)から、モード切替・VRAM 級ごとの分岐・
モデルの出し入れを外したもの。起動時(`load`)に TE / transformer_ref / VAE / Sol を載せ、以後は動かさない。
"""
from __future__ import annotations

import logging
import threading
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

from h3fast import config as C

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda")


class FastEngine:
    def __init__(self, profile: C.Profile):
        self.p = profile
        C.apply_env_defaults(profile)
        # 部品は環境変数を import 時に読むので、既定を入れてから読み込む
        from h3fast import lora, pins, prompt, quant, sol, te_stream  # noqa: F401

        self.pipe = None
        self.sol = None
        self.gen_lock = threading.Lock()      # TE + denoise(GPU の主担当)
        self.decode_lock = threading.Lock()   # Sol デコード(前の本のデコードと次の denoise が重なる)
        self.loaded = False
        self._ref_park: _PinnedPark | None = None   # transformer_ref: base を使う間と、末尾固定の符号化の間は退避
        self._base_park: _PinnedPark | None = None  # transformer(base): ref を使う間は退避
        self._variant: str | None = None            # GPU に置いてある系統("ref" / "base")
        self._vae_park: _PinnedPark | None = None   # video VAE: 符号化の窓の間だけ GPU に置く

    # ------------------------------------------------------------------ 常駐
    def load(self) -> dict:
        from diffusers import ModularPipeline
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForImageTextToText

        from h3fast import lora, pins, quant, sol, te_stream

        t0 = time.time(); p = self.p
        cap = os.getenv("H3FAST_VRAM_CAP_GIB", "").strip()
        if cap:
            # 小さい GPU の模擬(例: 96GB 機で 32GB 級を試す)。PyTorch の確保量(reserved)をこの上限に制限する。上限に当たると
            # 確保器はまず未使用のキャッシュを返してから再試行するので、「reserved の高水位」ではなく本当に必要な量で判定できる。
            # CUDA コンテキストやカーネル(確保器の外、約 1GiB)は含まないので、実機の容量より 1〜2GiB 小さく指定する。
            total = torch.cuda.get_device_properties(DEVICE).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 2**30 / total), 0)
            logger.info("VRAM cap: PyTorch の確保量を %sGiB に制限(GPU 全体 %.1fGiB)", cap, total / 2**30)
        pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
        pipe.register_to_config(reference_image_short_edge=p.ref_short_edge)
        pipe.load_components(names=["scheduler", "audio_scheduler"])  # 映像 shift 12 / 音声 3(768p の ref2v LoRA は shift 変更なし)
        # 短いクリップ(2.3s)を通すため、パイプラインの最小尺を下げる(移植元の _MMP.min_duration と同じ)
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline as _MMP
        _MMP.min_duration = property(lambda self, _v=p.min_seconds: _v)
        # 読み込みの順番は起動のピーク VRAM で決める(2026-12-09 実測): TE の bnb 読み込みは一時 +17.5GB、Sol の構築は一時 +15.7GB。
        # どちらも「その時点の常駐」に乗るので、常駐が無いうちに TE、次に Sol(VAE は CPU のまま)、その後 VAE → ref → base。
        # 旧順(VAE → TE → ref → base → Sol)はピーク 35.8GB、Sol を VAE の直後にしても 31.1GB で 32GB に収まらなかった。
        # TE(bnb-4bit・51 層のキャッシュ)→ diet → LM 層をピン留めホストへ(窓付きストリーム)
        if not (C.TE_CACHE_DIR / "config.json").exists():
            raise RuntimeError(f"TE の量子化キャッシュがありません: {C.TE_CACHE_DIR}(初回は setup で作る)")
        te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
        pipe.load_components(names=["tokenizer", "processor"])
        pipe.text_encoder = te
        te_stream._apply_te_diet(te)
        if os.getenv("H3_TE_PATCH_LINEAR", "1") == "1":
            te_stream._patch_embed_as_linear(te)   # vision tower の patch_embed(bf16 Conv3d の素朴経路 7〜14s)→ Linear 0.1ms
        pinned = te_stream.apply_te_stream(te, window=p.te_stream_window, min_free_ram_gb=10.0)
        torch.cuda.empty_cache()   # 読み込み中に確保した一時領域(reserved 約 21GB)を返す
        t_te = time.time(); logger.info("text_encoder resident (diet + stream %.2fGiB pinned, %.1fs). %s", pinned, t_te - t0, _gpu())
        # VAE(参照・端点・音声の符号化用。デコードは Sol)。video VAE は fp16 + autocast encode(移植元 H3_VIDEO_VAE_FP16)
        pipe.load_components(names=["vae", "audio_vae"], dtype=torch.float32)
        pipe.vae = pipe.vae.to(torch.float16)
        _orig_encode = pipe.vae.encode

        def _fp16_autocast_encode(sample, *args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=sample.is_cuda):
                return _orig_encode(sample, *args, **kwargs)

        pipe.vae.encode = _fp16_autocast_encode
        # Sol(高速エンジン、事前構築、fp32 本体は構築後に実行体と重みを共有)。VAE はまだ CPU(config だけ使う)
        self.sol = sol._SolDecodeVAE(pipe.vae.config, DEVICE)
        self.sol._runner = None
        self.sol.pad_classes = tuple(t for _sec, t in p.length_classes)   # 長さの級(クリップの T 以上の最小の固定長に詰める)
        t_sol = time.time(); logger.info("Sol resident (%.1fs). %s", t_sol - t_te, _gpu())
        pipe.vae.to(DEVICE); pipe.audio_vae.to(DEVICE)
        pipe.audio_vae.set_attention_backend("native")
        self._vae_park = _PinnedPark("vae", pipe.vae)
        self._vae_park.park()   # 符号化の窓でだけ戻す(常駐 −4.85GiB)。ref / base を読む前に降ろして起動のピークを 28 → 23GB に
        t_vae = time.time(); logger.info("vae/audio_vae resident (video VAE parked) (%.1fs). %s", t_vae - t_sol, _gpu())
        # transformer_ref(NVFP4 キャッシュ)→ turbo LoRA → attention backend → ブロック compile
        if not (C.REF_CACHE_DIR / "config.json").exists():
            raise RuntimeError(f"transformer_ref の量子化キャッシュがありません: {C.REF_CACHE_DIR}(初回は setup で作る)")
        snapshot = quant.pruned_snapshot_dir(C.PRUNED_REPO, weights=False)
        tr = quant.load_pruned_ref_from_cache(C.REF_CACHE_DIR, snapshot, DEVICE, 256, quant=p.quant)
        pipe.transformer_ref = tr
        lora_path = hf_hub_download(C.LORA_REPO, p.lora_file_ref)
        n = lora.apply_diffusers_turbo_lora(tr, lora_path, lora.resolve_turbo_lora_scale(lora.detect_turbo_lora_format(lora_path), lora_path))
        tr.set_attention_backend(p.attn_backend)
        quant.compile_transformer_blocks(tr)
        t_tr = time.time(); logger.info("transformer_ref resident (LoRA %d layers, compiled, %.1fs). %s", n, t_tr - t_vae, _gpu())
        # transformer(base、t2va / fl2va 用)。32GB では ref と同居させないので、ref を pinned へ退避してから読む
        self._ref_park = _PinnedPark("transformer_ref", tr); self._ref_park.park()
        if not (C.BASE_CACHE_DIR / "config.json").exists():
            raise RuntimeError(f"transformer(base)の量子化キャッシュがありません: {C.BASE_CACHE_DIR}(初回は setup で作る)")
        base = quant.load_pruned_ref_from_cache(C.BASE_CACHE_DIR, snapshot, DEVICE, 256, quant=p.base_quant)
        lora_b = hf_hub_download(C.LORA_REPO, C.LORA_FILE_BASE)
        nb = lora.apply_diffusers_turbo_lora(base, lora_b, _lora_scale_from_metadata(lora_b))
        base.set_attention_backend(p.attn_backend)
        quant.compile_transformer_blocks(base)
        pipe.transformer = base
        self._base_park = _PinnedPark("transformer", base)
        self._variant = "base"; pipe.scheduler.set_shift(C.VIDEO_SHIFT_BASE)
        t_b = time.time(); logger.info("transformer (base) resident (LoRA %d layers, compiled, %.1fs; ref parked). %s", nb, t_b - t_tr, _gpu())
        pins._install_last_pin_hook()
        self._load_known_shapes()
        for k in self.sol._dec._engines:   # 起動時の暖機で組んだ形
            self._remember_shape(tuple(k))
        logger.info("Sol shapes known on this machine: %d(%s)。予算: 定常 %d / 初回構築 %d トークン(VRAM %s GiB)",
                    len(self._known_shapes), C.SHAPES_FILE, p.max_tokens, p.max_tokens_first,
                    f"{C.detect_vram_gib():.1f}" if C.detect_vram_gib() else "?")
        self.pipe = pipe; self.loaded = True
        logger.info("engine ready in %.1fs. %s", time.time() - t0, _gpu())
        torch.cuda.reset_peak_memory_stats(DEVICE)  # 以後の peak_vram_gb は生成のもの(読み込み時の一時ピークを含めない)
        return _gpu()

    # ------------------------------------------------------------------ 系統の切替と Sol の形
    def _use_variant(self, variant: str) -> float:
        """"ref"(ref2va)か "base"(t2va / fl2va)を GPU に置き、もう一方を pinned へ退避する(実測 0.4s)。映像 shift も合わせる。
        gen_lock の中で呼ぶ。"""
        if self._variant == variant:
            return 0.0
        t0 = time.time()
        if variant == "ref":
            self._base_park.park(); self._ref_park.restore(); self.pipe.scheduler.set_shift(C.VIDEO_SHIFT_REF)
        elif variant == "base":
            self._ref_park.park(); self._base_park.restore(); self.pipe.scheduler.set_shift(C.VIDEO_SHIFT_BASE)
        else:
            raise ValueError(variant)
        self._variant = variant
        dt = time.time() - t0
        logger.info("variant -> %s (%.2fs). %s", variant, dt, _gpu())
        return dt

    # ---- 一度組んだ Sol の形の記録(初回構築の予算を当てるかどうか)----
    def known_shapes(self) -> frozenset:
        built = set(getattr(self, "_known_shapes", set()))
        if self.sol is not None:
            built.update(tuple(k) for k in self.sol._dec._engines)
        return frozenset(built)

    def _load_known_shapes(self) -> None:
        self._known_shapes: set[tuple[int, int, int]] = set()
        try:
            if C.SHAPES_FILE.is_file():
                self._known_shapes = {tuple(x) for x in json.loads(C.SHAPES_FILE.read_text())}
        except (OSError, ValueError) as exc:
            logger.warning("sol_shapes.json を読めない(%s)。初回構築の予算で始める", exc)

    def _remember_shape(self, key: tuple[int, int, int]) -> None:
        if key in self._known_shapes:
            return
        self._known_shapes.add(key)
        try:
            C.SHAPES_FILE.parent.mkdir(parents=True, exist_ok=True)
            C.SHAPES_FILE.write_text(json.dumps(sorted(self._known_shapes)))
        except OSError as exc:
            logger.warning("sol_shapes.json を書けない: %s", exc)

    def _check_shape(self, width: int, height: int, seconds: float) -> int:
        """形・長さの検査。戻り値はこのクリップの Sol 固定長 T(長さの級)。"""
        return C.check_shape(width, height, seconds, self.p, self.known_shapes())

    def _ensure_sol_shape(self, width: int, height: int, pad_t: int) -> float:
        """Sol の高速実行体は 1 つだけ常駐。形 (T,H,W) が違えば古いものを捨ててから作り直す。decode_lock の中で呼ぶ。
        H3_SOL_SHARE_WEIGHTS=1(既定)では本体の重みが実行体の bf16 と共有されているので、転送なしで作業領域だけ作る
        (実測 1.0〜3.0s、ピークは常駐 +約 2GB。その形をこの機械で初めて使う時だけ Triton の自動調整で 40〜90s・一時 +3.5〜5GB)。
        共有なしの旧経路は fp32 本体 6.5GB を構築の間だけ GPU へ戻す(ピーク +6.5GB)。"""
        dec = self.sol._dec
        key = (pad_t, height // 16, width // 16)
        if key in dec._engines:
            return 0.0
        t0 = time.time()
        shared = getattr(self.sol, "_weights_shared", False)
        while dec._engines:
            dec._engines.popitem(last=False)
        torch.cuda.synchronize(DEVICE); torch.cuda.empty_cache()
        if not shared:
            dec.model.to(DEVICE)
        try:
            with torch.inference_mode(False), torch.no_grad():
                dec._get(*key)
                dec.decode_rgb_uint8(torch.zeros(1, key[0], 24, key[1], key[2], device=DEVICE, dtype=torch.bfloat16))
        finally:
            if not shared:
                dec.model.to("cpu")
            torch.cuda.synchronize(DEVICE); torch.cuda.empty_cache()
        dt = time.time() - t0
        self._remember_shape(key)
        logger.info("Sol engine rebuilt for (T,H,W)=%s in %.2fs (weights %s). %s", key, dt,
                    "shared" if shared else "fp32 model moved in", _gpu())
        return dt

    def prepare(self, width: int, height: int, seconds: float, park: bool = False) -> dict:
        """形・長さを指定した時点で Sol の実行体を作っておく(A)。生成の最中には重ねない(gen_lock + decode_lock)。
        transformer は warmup 後は動的形状で動くので、形ごとの再コンパイルは要らない(2026-12-09 実測: 768 / 1024 / 640 で再コンパイルなし)。
        park=True は構築の間 transformer を pinned へ退避する(次の生成で 0.35s かけて戻る)。初めての形の自動調整は一時メモリが大きく
        (1280×704 で常駐 +15GB、ピーク 38GB)、32GB 機ではこれなしに暖機できない。暖機スクリプト用。"""
        pad_t = self._check_shape(width, height, seconds)
        t0 = time.time()
        with self.gen_lock, self.decode_lock, torch.no_grad():
            if park and self.p.vram_timeshare:
                self._park_transformer_for_decode()
            dt = self._ensure_sol_shape(width, height, pad_t)
        return {"width": width, "height": height, "seconds": seconds, "pad_t": pad_t, "sol_build_s": round(dt, 3),
                "total_s": round(time.time() - t0, 3), "resident": (pad_t, height // 16, width // 16), **_gpu()}

    # ---- vram_timeshare(B): denoise と decode で VRAM を時間で分ける ----
    def _before_denoise(self) -> None:
        """クリップの最初(transformer の復帰・文章の符号化の前)に Sol の作業領域を解放する。前の本の decode が走っていれば
        終わるまで待つ(重ね合わせは止まる)。"""
        if self.p.vram_timeshare:
            with self.decode_lock:
                self.sol.release_workspace()

    def _park_transformer_for_decode(self) -> None:
        """decode の間 transformer(12.5〜13GB)を pinned へ退避する。戻すのは次の本の _use_variant(0.4s)。"""
        if not self.p.vram_timeshare or self._variant is None:
            return
        park = self._ref_park if self._variant == "ref" else self._base_park
        park.park()
        self._variant = None

    # ------------------------------------------------------------------ 生成
    def generate_ref2va(self, *, prompt: str, image: Path | list[Path], audio: Path | None, seconds: float, seed: int, out: Path,
                        first_frame: Image.Image | None = None, last_frame: Image.Image | None = None,
                        steps: int | None = None, video_vf: str | None = None, mute: bool = False, crf: int | None = None,
                        width: int | None = None, height: int | None = None,
                        vocal_lock: bool = False, ref_short_edge: int | None = None) -> dict:
        """参照画像(1 枚か複数枚、順に <Picture N>)+ 音声(任意)→ mp4。audio=None なら音も H3 が作る。先頭・末尾は指定画像で固定できる(任意)。
        vocal_lock=True は音声潜在を参照の音声で固定する(発話の口の同期向け、r-n-v 由来。既定は公式の ref2va と同じく固定しない)。
        ref_short_edge は参照画像の短辺(既定 Profile.ref_short_edge)。"""
        from diffusers.modular_pipelines import PipelineState
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3AudioReference, MiniMaxH3ImageReference
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3PrepareConditionLatentsStep, MiniMaxH3PrepareLatentsStep, MiniMaxH3Ref2VAPrepareLatentsStep,
            MiniMaxH3Ref2VAPrepareLayoutStep,
        )
        from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
        from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3Ref2VADenoiseStep

        from h3fast import mux, pins, prompt as P

        assert self.loaded, "load() が先"
        p, pipe = self.p, self.pipe
        steps = steps or p.steps
        width, height = width or p.width, height or p.height
        pad_t = self._check_shape(width, height, seconds)
        t_start = time.time(); timings: dict = {}
        phase_peaks: dict[str, float] = {}
        phase_reserved: dict[str, float] = {}

        def mark(name: str) -> None:
            phase_peaks[name] = round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2)
            phase_reserved[name] = round(torch.cuda.max_memory_reserved(DEVICE) / 1e9, 2)   # 確保済み(未使用を含む)。GPU 全体との差の内訳用
            torch.cuda.reset_peak_memory_stats(DEVICE)

        images = list(image) if isinstance(image, (list, tuple)) else [image]
        references = [MiniMaxH3ImageReference.from_file(str(im)) for im in images]
        if audio is not None:
            references.append(MiniMaxH3AudioReference.from_file(str(audio)))
        num_frames = C.seconds_to_num_frames(seconds, p)
        with self.gen_lock:
            timings["queue_wait_s"] = round(time.time() - t_start, 3)   # 前の本を待った時間(符号化の時間に混ぜない)
            # パイプライン共有の設定なので、必ず gen_lock の中で入れる(外だと、待っている別のジョブの値で生成中の本が作られる)
            pipe.register_to_config(reference_image_short_edge=int(ref_short_edge or p.ref_short_edge))
            self._before_denoise()
            timings["switch_s"] = round(self._use_variant("ref"), 3)
            t_enc = time.time()
            state = PipelineState()
            for k, v in (("prompt", prompt), ("references", references), ("height", height), ("width", width),
                         ("num_frames", num_frames), ("generator", torch.Generator(device="cpu").manual_seed(seed)),
                         ("num_inference_steps", steps), ("output_type", "pt"), ("attention_kwargs", None),
                         ("latents", None), ("audio_latents", None)):
                state.set(k, v)
            _, state = MiniMaxH3Ref2VASetupStep()(pipe, state)
            actual_num_frames = state.get("num_frames")
            # プロンプト + 参照の埋め込み(同じ組ならキャッシュ、参照だけ同じなら prefix cache)
            key = P._prompt_embeds_cache_key(prompt, state.get("normalized_references"), pipe.text_encoder, DEVICE, torch.bfloat16)
            cached = P._prompt_embeds_cache_get(key)
            if cached is not None:
                prompt_embeds, text_token_tags = cached
            else:
                with torch.no_grad():
                    enc = P._encode_ref2va_prompt_prefix_cached(pipe, prompt, state.get("normalized_references"), device=DEVICE, dtype=torch.bfloat16)
                    if enc is None:
                        enc = P._encode_ref2va_prompt(pipe, prompt, state.get("normalized_references"), device=DEVICE, dtype=torch.bfloat16)
                prompt_embeds, text_token_tags = enc
                P._prompt_embeds_cache_put(key, prompt_embeds, text_token_tags)
            state.set("prompt_embeds", prompt_embeds); state.set("text_token_tags", text_token_tags)
            timings["text_encode_s"] = round(time.time() - t_enc, 3); mark("text_encode")   # 設定 + 参照プレフィックス + 継続(キャッシュ命中なら数十 ms)
            # 参照の符号化(latent cache)、先頭・末尾固定の符号化、音声の固定
            t1 = time.time()
            state = self._encode_window(state, first_frame, last_frame); mark("encode_window")
            vl = pins._build_vocal_lock_latents(pipe, references, actual_num_frames) if (vocal_lock and audio is not None) else None; mark("vocal_lock")
            if vl is not None:
                state.set("audio_latents", vl)
            _, state = MiniMaxH3Ref2VAPrepareLayoutStep()(pipe, state)
            _, state = MiniMaxH3PrepareConditionLatentsStep()(pipe, state)
            _, state = MiniMaxH3PrepareLatentsStep()(pipe, state)
            _, state = MiniMaxH3Ref2VAPrepareLatentsStep()(pipe, state)
            orig_rows = pins._inflate_vocal_lock_condition_rows(state, state.get("num_audio_latents"), pipe.audio_channels) if vl is not None else None
            pins._apply_frame0_pin(pipe, state)
            _, state = P._make_set_timesteps_step()(pipe, state)
            prior = [float(x) for x in os.environ.get("H3FAST_PRIOR_SIGMAS", "").split(",") if x.strip()]
            if prior:
                pins._apply_static_prior(pipe, state, prior + [0.0])
            leak = float(os.environ.get("H3FAST_PRIOR_LEAK", "0") or 0)
            if leak:
                pins._apply_signal_leak(pipe, state, leak, int(os.environ.get("H3FAST_PRIOR_LEAK_LP", "0") or 0))
            pins._apply_last_pin(pipe, state)
            timings["prepare_s"] = round(time.time() - t1, 3)
            # デノイズ
            t2 = time.time(); step_times: list[float] = []
            denoise = MiniMaxH3Ref2VADenoiseStep(); orig_loop = denoise.loop_step

            # 構図の逸脱(全身の参照が顔アップに寄る)は 1 回目の評価で決まる。x0 の推定と端点の静止潜在の cos 類似度が
            # しきい値を下回ったら、生成行のノイズを引き直して 1 回目だけやり直す(最大 retries 回、全部だめなら最良の回)。
            probe = os.environ.get("H3FAST_DRIFT_PROBE") == "1"
            retries = int(os.environ.get("H3FAST_DRIFT_RETRY", "0"))
            min_cos = float(os.environ.get("H3FAST_DRIFT_MIN_COS", "0.6"))

            def first_step_score(before, bstate) -> float | None:
                cos = pins._first_step_drift(pipe, state, before, bstate.latents[bstate.num_condition_video_rows:])
                if not cos:
                    return None
                body = cos[:-2]   # 末尾 2 フレームは末尾固定で上書き済み
                return sum(body) / len(body)

            def timed(components, bstate, i, t):
                ts = time.time()
                if i != 0 or not (probe or retries):
                    r = orig_loop(components, bstate, i=i, t=t); step_times.append(time.time() - ts); return r
                ncond = bstate.num_condition_video_rows
                before, abefore = bstate.latents[ncond:].clone(), bstate.audio_latents.clone()
                steps0 = (components.scheduler._step_index, components.audio_scheduler._step_index)
                tail = getattr(pins._FRAME0_TL, "last_rows", None)
                n_free = before.shape[0] - (tail.shape[0] if tail is not None else 0)   # 末尾固定の行は引き直さない
                best = None
                for attempt in range(retries + 1):
                    if attempt:
                        x = before.clone()
                        x[:n_free] = torch.randn(x[:n_free].shape, generator=torch.Generator().manual_seed(seed + 7919 * attempt)
                                                 ).to(x.device, x.dtype)
                        bstate.latents[ncond:] = x; bstate.audio_latents.copy_(abefore)
                        components.scheduler._step_index, components.audio_scheduler._step_index = steps0
                    r = orig_loop(components, bstate, i=i, t=t)
                    score = first_step_score(before if not attempt else x, bstate)
                    logger.info("drift probe: attempt %d x0 vs endpoint cos mean %s", attempt, None if score is None else round(score, 3))
                    if score is None or score >= min_cos:
                        best = None
                        break
                    if best is None or score > best[0]:
                        best = (score, bstate.latents.clone(), bstate.audio_latents.clone())
                if best is not None and attempt == retries:   # 全部しきい値未満 → 最良の回に戻す
                    bstate.latents.copy_(best[1]); bstate.audio_latents.copy_(best[2])
                    logger.warning("drift probe: all %d attempts below %.2f, kept best %.3f", retries + 1, min_cos, best[0])
                timings["drift_attempts"] = attempt + 1
                step_times.append(time.time() - ts)
                return r

            denoise.loop_step = timed
            _, state = denoise(pipe, state)
            if orig_rows is not None:
                pins._restore_vocal_lock_condition_rows(state, orig_rows)
            pins._restore_frame0_pin(state)
            _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
            torch.cuda.synchronize(DEVICE)
            timings["denoise_s"] = round(time.time() - t2, 3); timings["step_times_s"] = [round(x, 3) for x in step_times]
            lat, alat = state.get("latents"), state.get("audio_latents")
            mark("denoise")
            state = None
            # デコード(別ロック。vram_timeshare なら transformer を退避し作業領域を確保してから。重ね合わせは次の本の
            # _before_denoise が待つ)と書き出し
            with self.decode_lock, torch.no_grad():
                t3 = time.time()
                self._park_transformer_for_decode()
                timings["sol_rebuild_s"] = round(self._ensure_sol_shape(width, height, pad_t), 3)
                self.sol.acquire_workspace()
                frames_uint8, audio_np = self._decode(lat, alat)
                timings["decode_s"] = round(time.time() - t3, 3); mark("decode")
                del lat, alat
        t4 = time.time()
        mux._mux_mp4_ffmpeg(frames_uint8, audio_np, pipe.audio_sampling_rate, C.FPS, out, mute, video_vf or p.video_vf, crf)
        timings["mux_s"] = round(time.time() - t4, 3)
        timings.update(total_s=round(time.time() - t_start, 3), num_frames=int(frames_uint8.shape[0]),
                       peak_vram_gb=max(phase_peaks.values()), phase_peaks_gb=phase_peaks,
                       peak_reserved_gb=max(phase_reserved.values()), phase_reserved_gb=phase_reserved)
        logger.info("ref2va done: %s", timings)
        return {"mp4_path": str(out), **timings}

    def _decode(self, lat, alat):
        """映像潜在を Sol で uint8 のコマに、音声潜在を audio VAE で波形に。decode_lock の中で呼ぶ。"""
        pipe = self.pipe
        mean = torch.tensor(pipe.vae.config.latents_mean, device=DEVICE).view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=DEVICE).view(1, -1, 1, 1, 1)
        frames_uint8 = self.sol.decode_uint8(lat * std + mean)
        a_mean = torch.tensor(pipe.audio_vae.config.latents_mean, device=DEVICE).view(1, -1, 1)
        a_std = torch.tensor(pipe.audio_vae.config.latents_std, device=DEVICE).view(1, -1, 1)
        audio = pipe.audio_vae.decode(alat * a_std + a_mean, return_dict=False)[0].float().permute(1, 0, 2)
        return frames_uint8, audio[0].cpu().numpy()

    def generate_fl2va(self, *, prompt: str, first: Image.Image | None, last: Image.Image | None, seconds: float, seed: int, out: Path,
                       width: int | None = None, height: int | None = None, steps: int | None = None, video_vf: str | None = None,
                       mute: bool = False, crf: int | None = None) -> dict:
        """最初・最後のコマ(どちらか一方でも可)+ 文章 → 映像 + 音声。公式の fl2va ブロック列(Resize → FL2VA 文章符号化 → 端点の VAE 符号化 →
        layout → condition → latents → fl2va latents → timesteps → denoise → after_denoise)を t2va と同じ base + fl2v LoRA の常駐で回す。
        端点画像は呼び出し側でキャンバスの形に合わせておく(ResizeStep は最初のコマを引き伸ばし、最後のコマを cover で切る)。"""
        from diffusers.modular_pipelines import PipelineState
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3FL2VAPrepareLatentsStep, MiniMaxH3PrepareConditionLatentsStep, MiniMaxH3PrepareLatentsStep, MiniMaxH3PrepareLayoutStep,
        )
        from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3ResizeStep
        from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep
        from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3FL2VATextEncoderStep, MiniMaxH3KeyframeVaeEncoderStep

        from h3fast import mux, prompt as P

        assert self.loaded, "load() が先"
        assert first is not None or last is not None, "fl2va には最初か最後のコマが要る"
        p, pipe = self.p, self.pipe
        steps = steps or p.t2va_steps
        width, height = width or p.width, height or p.height
        pad_t = self._check_shape(width, height, seconds)
        t_start = time.time(); timings: dict = {}
        phase_peaks: dict[str, float] = {}
        phase_reserved: dict[str, float] = {}

        def mark(name: str) -> None:
            phase_peaks[name] = round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2)
            phase_reserved[name] = round(torch.cuda.max_memory_reserved(DEVICE) / 1e9, 2)   # 確保済み(未使用を含む)。GPU 全体との差の内訳用
            torch.cuda.reset_peak_memory_stats(DEVICE)

        num_frames = C.seconds_to_num_frames(seconds, p)
        with self.gen_lock, torch.no_grad():
            timings["queue_wait_s"] = round(time.time() - t_start, 3)
            self._before_denoise()
            timings["switch_s"] = round(self._use_variant("base"), 3)
            state = PipelineState()
            for k, v in (("prompt", prompt), ("image", first.convert("RGB") if first is not None else None),
                         ("last_image", last.convert("RGB") if last is not None else None),
                         ("height", height), ("width", width), ("num_frames", num_frames),
                         ("generator", torch.Generator(device="cpu").manual_seed(seed)), ("num_inference_steps", steps),
                         ("output_type", "pt"), ("attention_kwargs", None), ("latents", None), ("audio_latents", None),
                         ("condition_latents", None), ("audio_condition_latents", None)):
                state.set(k, v)
            _, state = MiniMaxH3ResizeStep()(pipe, state)
            t0 = time.time()
            _, state = MiniMaxH3FL2VATextEncoderStep()(pipe, state)   # 文章 + 端点のラベル(端点は視覚塔を通る)
            timings["text_encode_s"] = round(time.time() - t0, 3); mark("text_encode")
            t1 = time.time()
            self._vae_park.restore()
            try:
                _, state = MiniMaxH3KeyframeVaeEncoderStep()(pipe, state)
            finally:
                self._vae_park.park()
            timings["keyframe_encode_s"] = round(time.time() - t1, 3); mark("keyframe_encode")
            t1 = time.time()
            for step in (MiniMaxH3PrepareLayoutStep(), MiniMaxH3PrepareConditionLatentsStep(), MiniMaxH3PrepareLatentsStep(),
                         MiniMaxH3FL2VAPrepareLatentsStep(), P._make_set_timesteps_step()):
                _, state = step(pipe, state)
            timings["prepare_s"] = round(time.time() - t1, 3)
            t2 = time.time(); step_times: list[float] = []
            denoise = MiniMaxH3DenoiseStep(); orig_loop = denoise.loop_step

            def timed(components, bstate, i, t):
                ts = time.time(); r = orig_loop(components, bstate, i=i, t=t); step_times.append(time.time() - ts); return r

            denoise.loop_step = timed
            _, state = denoise(pipe, state)
            _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
            torch.cuda.synchronize(DEVICE)
            timings["denoise_s"] = round(time.time() - t2, 3); timings["step_times_s"] = [round(x, 3) for x in step_times]
            lat, alat = state.get("latents"), state.get("audio_latents")
            mark("denoise")
            state = None
            with self.decode_lock, torch.no_grad():
                t3 = time.time()
                self._park_transformer_for_decode()
                timings["sol_rebuild_s"] = round(self._ensure_sol_shape(width, height, pad_t), 3)
                self.sol.acquire_workspace()
                frames_uint8, audio_np = self._decode(lat, alat)
                timings["decode_s"] = round(time.time() - t3, 3); mark("decode")
                del lat, alat
        t4 = time.time()
        mux._mux_mp4_ffmpeg(frames_uint8, audio_np, pipe.audio_sampling_rate, C.FPS, out, mute, video_vf or p.video_vf, crf)
        timings["mux_s"] = round(time.time() - t4, 3)
        timings.update(total_s=round(time.time() - t_start, 3), num_frames=int(frames_uint8.shape[0]),
                       peak_vram_gb=max(phase_peaks.values()), phase_peaks_gb=phase_peaks,
                       peak_reserved_gb=max(phase_reserved.values()), phase_reserved_gb=phase_reserved)
        logger.info("fl2va done: %s", timings)
        return {"mp4_path": str(out), **timings}

    def generate_t2va(self, *, prompt: str, seconds: float, seed: int, out: Path, width: int | None = None, height: int | None = None,
                      steps: int | None = None, video_vf: str | None = None, mute: bool = False, crf: int | None = None) -> dict:
        """文章 → 映像 + 音声(H3 自身が音声も作る)。参照画像なし。公式の t2va ブロック列をそのまま使う(段階 A の計測: 352×640・7.29s・
        評価 4 回で 7.4s = 文章の符号化 0.36 + denoise 6.0 + Sol 0.6 + 書き出し 0.4)。"""
        from diffusers.modular_pipelines import PipelineState
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3NoKeyframeAnchorsStep, MiniMaxH3PrepareLatentsStep, MiniMaxH3PrepareLayoutStep,
        )
        from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep
        from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep

        from h3fast import mux, prompt as P

        assert self.loaded, "load() が先"
        p, pipe = self.p, self.pipe
        steps = steps or p.t2va_steps
        width, height = width or p.width, height or p.height
        pad_t = self._check_shape(width, height, seconds)
        t_start = time.time(); timings: dict = {}
        phase_peaks: dict[str, float] = {}
        phase_reserved: dict[str, float] = {}

        def mark(name: str) -> None:
            phase_peaks[name] = round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2)
            phase_reserved[name] = round(torch.cuda.max_memory_reserved(DEVICE) / 1e9, 2)   # 確保済み(未使用を含む)。GPU 全体との差の内訳用
            torch.cuda.reset_peak_memory_stats(DEVICE)

        num_frames = C.seconds_to_num_frames(seconds, p)
        with self.gen_lock, torch.no_grad():
            timings["queue_wait_s"] = round(time.time() - t_start, 3)
            self._before_denoise()
            timings["switch_s"] = round(self._use_variant("base"), 3)
            state = PipelineState()
            for k, v in (("prompt", prompt), ("height", height), ("width", width), ("num_frames", num_frames),
                         ("generator", torch.Generator(device="cpu").manual_seed(seed)), ("num_inference_steps", steps),
                         ("output_type", "pt"), ("attention_kwargs", None), ("latents", None), ("audio_latents", None)):
                state.set(k, v)
            t0 = time.time()
            _, state = MiniMaxH3TextEncoderStep()(pipe, state)   # 文章だけ(視覚塔は通らない)
            timings["text_encode_s"] = round(time.time() - t0, 3); mark("text_encode")
            t1 = time.time()
            for step in (MiniMaxH3NoKeyframeAnchorsStep(), MiniMaxH3PrepareLayoutStep(), MiniMaxH3PrepareLatentsStep(),
                         P._make_set_timesteps_step()):
                _, state = step(pipe, state)
            timings["prepare_s"] = round(time.time() - t1, 3)
            t2 = time.time(); step_times: list[float] = []
            denoise = MiniMaxH3DenoiseStep(); orig_loop = denoise.loop_step

            def timed(components, bstate, i, t):
                ts = time.time(); r = orig_loop(components, bstate, i=i, t=t); step_times.append(time.time() - ts); return r

            denoise.loop_step = timed
            _, state = denoise(pipe, state)
            _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
            torch.cuda.synchronize(DEVICE)
            timings["denoise_s"] = round(time.time() - t2, 3); timings["step_times_s"] = [round(x, 3) for x in step_times]
            lat, alat = state.get("latents"), state.get("audio_latents")
            mark("denoise")
            state = None
            with self.decode_lock, torch.no_grad():
                t3 = time.time()
                self._park_transformer_for_decode()
                timings["sol_rebuild_s"] = round(self._ensure_sol_shape(width, height, pad_t), 3)
                self.sol.acquire_workspace()
                frames_uint8, audio_np = self._decode(lat, alat)
                timings["decode_s"] = round(time.time() - t3, 3); mark("decode")
                del lat, alat
        t4 = time.time()
        mux._mux_mp4_ffmpeg(frames_uint8, audio_np, pipe.audio_sampling_rate, C.FPS, out, mute, video_vf or p.video_vf, crf)
        timings["mux_s"] = round(time.time() - t4, 3)
        timings.update(total_s=round(time.time() - t_start, 3), num_frames=int(frames_uint8.shape[0]),
                       peak_vram_gb=max(phase_peaks.values()), phase_peaks_gb=phase_peaks,
                       peak_reserved_gb=max(phase_reserved.values()), phase_reserved_gb=phase_reserved)
        logger.info("t2va done: %s", timings)
        return {"mp4_path": str(out), **timings}


    # ---- 符号化(video VAE)の窓: 参照・端点がキャッシュに無いときだけ VAE を GPU へ戻し、末尾固定の符号化なら transformer_ref を退避 ----
    def _encode_window(self, state, first_frame, last_frame):
        """参照の符号化と先頭・末尾固定の符号化をまとめて行う。video VAE(4.85GiB)は普段 pinned に退避してあり、
        ここで要るときだけ戻す(参照・端点画像ごとに 1 回)。末尾固定の静止 22 コマ符号化は +10GB 要る
        (352×640 で 27.9 → 38.5GB、32GB 機で OOM)ので、その間だけ transformer_ref(12.97GiB)も退避する。"""
        from h3fast import pins, prompt as P

        pins.set_request_first_frame(first_frame, last_frame)
        need_vae = P._ref_needs_encode(self.pipe, state) or pins._pins_need_encode(state)
        park_ref = pins._last_pin_needs_encode(state)
        t0 = time.time()
        if park_ref:
            self._ref_park.park()
        if need_vae:
            self._vae_park.restore()
        try:
            state, _ = P._ref2va_encode_references(self.pipe, state)
            pins._build_frame0_pin_latents(self.pipe, state)
        finally:
            if need_vae:
                self._vae_park.park()
            if park_ref:
                torch.cuda.empty_cache()
                self._ref_park.restore()
        if need_vae:
            logger.info("encode window: vae restored%s (%.2fs incl. park/restore)", ", transformer_ref parked" if park_ref else "",
                        time.time() - t0)
        return state

    def mem_report(self) -> dict:
        """常駐の内訳(GiB): 部品ごとの CUDA テンソル合計と、allocator の合計。"""
        import itertools

        def gib(mod) -> float:
            seen: set[int] = set(); n = 0
            for t in itertools.chain(mod.parameters(), mod.buffers()):
                if id(t) not in seen and t.device.type == "cuda":
                    seen.add(id(t)); n += t.numel() * t.element_size()
            return round(n / 2**30, 2)

        pipe = self.pipe
        rep = {"transformer_ref": gib(pipe.transformer_ref), "transformer": gib(pipe.transformer), "text_encoder": gib(pipe.text_encoder),
               "vae": gib(pipe.vae), "audio_vae": gib(pipe.audio_vae), "variant": self._variant}
        # Sol: 参照モデル(退避済みなら 0)と、形ごとの高速実行体(nn.Module ではないので属性を走査)
        dec = self.sol._dec
        rep["sol_ref_model"] = gib(dec.model)
        rep["sol_fast_engines"] = round(sum(_obj_cuda_gib(e) for e in dec._engines.values()), 2)
        rep["sum_components"] = round(sum(v for k, v in rep.items() if isinstance(v, float)), 2)
        rep.update(allocated=round(torch.cuda.memory_allocated(DEVICE) / 2**30, 2), reserved=round(torch.cuda.memory_reserved(DEVICE) / 2**30, 2))
        return rep

    def warmup(self, out_dir: Path | None = None) -> dict:
        """起動直後に最短クリップを t2va と ref2va で 1 本ずつ作って初回コスト(compile の実行・カーネル選択)を払う。
        両系統の pinned マスターもここで出来る。終わると base(t2va)が GPU に残る。"""
        import tempfile
        import wave

        import numpy as np

        d = Path(out_dir or tempfile.mkdtemp(prefix="h3fast-warm-"))
        img = d / "gray.png"; wav = d / "silence.wav"; mp4 = d / "warm.mp4"
        Image.fromarray(np.full((self.p.height, self.p.width, 3), 128, dtype=np.uint8)).save(img)
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(np.zeros(int(16000 * self.p.min_seconds), dtype=np.int16).tobytes())
        endpoint = Image.open(img)
        t = time.time()
        r = self.generate_ref2va(prompt="A person stays still.", image=img, audio=wav, seconds=self.p.min_seconds, seed=0, out=mp4,
                                 first_frame=endpoint, last_frame=endpoint, mute=True)
        r2 = self.generate_t2va(prompt="A quiet empty room.", seconds=self.p.min_seconds, seed=0, out=d / "warm-t2va.mp4", mute=True)
        r["t2va_total_s"] = r2.get("total_s")
        # 暖機用の埋め込み・潜在をキャッシュに残さない(灰色画像は二度と来ない)
        from h3fast import pins, prompt as P
        P._prompt_embeds_cache.clear()
        pins._PIN_LATENT_CACHE.clear()
        logger.info("warmup done in %.1fs (peaks %s)", time.time() - t, r.get("phase_peaks_gb"))
        return r


class _PinnedPark:
    """モジュールを保持したまま GPU 上の重み実体だけを pinned ホストのマスターへ付け替えて VRAM を空ける(production runner の
    _pinned_park / _pinned_restore の移植)。初回のみ D2H コピーでマスターを作り、以後は `t.data` のポインタ差し替えだけ。"""

    def __init__(self, name: str, module: torch.nn.Module):
        self.name, self.module, self.pairs, self.parked = name, module, None, False

    def park(self) -> None:
        import itertools

        if self.parked:
            return
        if self.pairs is None:
            t0 = time.time(); seen: set[int] = set(); pairs = []
            for t in itertools.chain(self.module.parameters(), self.module.buffers()):
                if id(t) in seen or t.device.type != "cuda":
                    continue
                seen.add(id(t))
                master = t.data.detach().to("cpu", copy=True).pin_memory()
                pairs.append((t, master)); t.data = master
            self.pairs = pairs
            logger.info("%s: pinned masters built (%.2fGiB, %d tensors, %.1fs)", self.name,
                        sum(m.numel() * m.element_size() for _, m in pairs) / 2**30, len(pairs), time.time() - t0)
        else:
            for t, master in self.pairs:
                t.data = master
        self.parked = True
        torch.cuda.empty_cache()

    def restore(self) -> None:
        if not self.parked:
            return
        for t, master in self.pairs:
            t.data = master.to(DEVICE, non_blocking=True)
        torch.cuda.synchronize(DEVICE)
        self.parked = False


def _lora_scale_from_metadata(lora_path: str) -> float:
    """LoRA ファイルの metadata(alpha / rank)から強度を決める。部品の lora.py は import 時に読んだ H3_TURBO_LORA_SCALE(ref2va 用の
    0.05)を優先するので、base 用にはそれを一時的に外して解決する。"""
    from h3fast import lora

    saved = lora.H3_TURBO_LORA_SCALE_RAW
    lora.H3_TURBO_LORA_SCALE_RAW = ""
    try:
        return lora.resolve_turbo_lora_scale(lora.detect_turbo_lora_format(lora_path), lora_path)
    finally:
        lora.H3_TURBO_LORA_SCALE_RAW = saved


def _obj_cuda_gib(obj, depth: int = 3, seen: set | None = None) -> float:
    """任意のオブジェクトが(属性・list・dict 経由で)握っている CUDA テンソルの合計 GiB。"""
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen:
        return 0.0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size() / 2**30 if obj.device.type == "cuda" else 0.0
    if isinstance(obj, torch.nn.Module):
        return sum(_obj_cuda_gib(t, 0, seen) for t in list(obj.parameters()) + list(obj.buffers()))
    if isinstance(obj, dict):
        return sum(_obj_cuda_gib(v, depth - 1, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_obj_cuda_gib(v, depth - 1, seen) for v in obj)
    if hasattr(obj, "__dict__"):
        return sum(_obj_cuda_gib(v, depth - 1, seen) for v in vars(obj).values())
    return 0.0


def _gpu() -> dict:
    return {"allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2), "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
