"""h3-fast-engine の本体: 固定の形で全部を常駐させ、ref2va(参照画像 + 音声の固定)を 1 本数秒で返す。

移植元 diffusers-movie-server の generate_ref2va(docs/port-notes-generate_ref2va.txt)から、モード切替・VRAM 級ごとの分岐・
モデルの出し入れを外したもの。起動時(`load`)に TE / transformer_ref / VAE / Sol を載せ、以後は動かさない。
"""
from __future__ import annotations

import logging
import threading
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
        self._ref_park: _PinnedPark | None = None   # transformer_ref: 末尾固定の符号化の間だけ退避
        self._vae_park: _PinnedPark | None = None   # video VAE: 符号化の窓の間だけ GPU に置く

    # ------------------------------------------------------------------ 常駐
    def load(self) -> dict:
        from diffusers import ModularPipeline
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForImageTextToText

        from h3fast import lora, pins, quant, sol, te_stream

        t0 = time.time(); p = self.p
        pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
        pipe.register_to_config(reference_image_short_edge=p.ref_short_edge)
        pipe.load_components(names=["scheduler", "audio_scheduler"])  # 映像 shift 12 / 音声 3(768p の ref2v LoRA は shift 変更なし)
        # 短いクリップ(2.3s)を通すため、パイプラインの最小尺を下げる(移植元の _MMP.min_duration と同じ)
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline as _MMP
        _MMP.min_duration = property(lambda self, _v=p.min_seconds: _v)
        # VAE(参照・端点・音声の符号化用。デコードは Sol)。video VAE は fp16 + autocast encode(移植元 H3_VIDEO_VAE_FP16)
        pipe.load_components(names=["vae", "audio_vae"], dtype=torch.float32)
        pipe.vae = pipe.vae.to(torch.float16)
        _orig_encode = pipe.vae.encode

        def _fp16_autocast_encode(sample, *args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=sample.is_cuda):
                return _orig_encode(sample, *args, **kwargs)

        pipe.vae.encode = _fp16_autocast_encode
        pipe.vae.to(DEVICE); pipe.audio_vae.to(DEVICE)
        pipe.audio_vae.set_attention_backend("native")
        t_vae = time.time(); logger.info("vae/audio_vae resident on GPU (%.1fs). %s", t_vae - t0, _gpu())
        # TE(bnb-4bit・51 層のキャッシュ)→ diet → LM 層をピン留めホストへ(窓付きストリーム)
        if not (C.TE_CACHE_DIR / "config.json").exists():
            raise RuntimeError(f"TE の量子化キャッシュがありません: {C.TE_CACHE_DIR}(初回は setup で作る)")
        te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
        pipe.load_components(names=["tokenizer", "processor"])
        pipe.text_encoder = te
        te_stream._apply_te_diet(te)
        pinned = te_stream.apply_te_stream(te, window=p.te_stream_window, min_free_ram_gb=10.0)
        t_te = time.time(); logger.info("text_encoder resident (diet + stream %.2fGiB pinned, %.1fs). %s", pinned, t_te - t_vae, _gpu())
        # transformer_ref(NVFP4 キャッシュ)→ turbo LoRA → attention backend → ブロック compile
        if not (C.REF_CACHE_DIR / "config.json").exists():
            raise RuntimeError(f"transformer_ref の量子化キャッシュがありません: {C.REF_CACHE_DIR}(初回は setup で作る)")
        snapshot = quant.pruned_snapshot_dir(C.PRUNED_REPO, weights=False)
        tr = quant.load_pruned_ref_from_cache(C.REF_CACHE_DIR, snapshot, DEVICE, 256, quant=p.quant)
        pipe.transformer_ref = tr
        lora_path = hf_hub_download(C.LORA_REPO, C.LORA_FILE_REF)
        n = lora.apply_diffusers_turbo_lora(tr, lora_path, lora.resolve_turbo_lora_scale(lora.detect_turbo_lora_format(lora_path), lora_path))
        tr.set_attention_backend(p.attn_backend)
        quant.compile_transformer_blocks(tr)
        t_tr = time.time(); logger.info("transformer_ref resident (LoRA %d layers, compiled, %.1fs). %s", n, t_tr - t_te, _gpu())
        # Sol(高速エンジン、事前構築、fp32 本体は構築後に CPU へ)
        self.sol = sol._SolDecodeVAE(pipe.vae.config, DEVICE)
        self.sol._runner = None
        pins._install_last_pin_hook()
        self._ref_park = _PinnedPark("transformer_ref", pipe.transformer_ref)
        self._vae_park = _PinnedPark("vae", pipe.vae)
        self._vae_park.park()   # 符号化の窓でだけ戻す(常駐 −4.85GiB)
        self.pipe = pipe; self.loaded = True
        logger.info("engine ready in %.1fs. %s", time.time() - t0, _gpu())
        torch.cuda.reset_peak_memory_stats(DEVICE)  # 以後の peak_vram_gb は生成のもの(読み込み時の一時ピークを含めない)
        return _gpu()

    # ------------------------------------------------------------------ 生成
    def generate_ref2va(self, *, prompt: str, image: Path, audio: Path, seconds: float, seed: int, out: Path,
                        first_frame: Image.Image | None = None, last_frame: Image.Image | None = None,
                        steps: int | None = None, video_vf: str | None = None, mute: bool = False) -> dict:
        """参照画像 1 枚 + 音声(vocal_lock で固定)→ mp4。先頭・末尾は指定画像で固定できる。"""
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
        t_start = time.time(); timings: dict = {}
        phase_peaks: dict[str, float] = {}

        def mark(name: str) -> None:
            phase_peaks[name] = round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2)
            torch.cuda.reset_peak_memory_stats(DEVICE)

        references = [MiniMaxH3ImageReference.from_file(str(image)), MiniMaxH3AudioReference.from_file(str(audio))]
        num_frames = C.seconds_to_num_frames(seconds, p)
        with self.gen_lock:
            state = PipelineState()
            for k, v in (("prompt", prompt), ("references", references), ("height", p.height), ("width", p.width),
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
            timings["text_encode_s"] = round(time.time() - t_start, 3); mark("text_encode")
            # 参照の符号化(latent cache)、先頭・末尾固定の符号化、音声の固定
            t1 = time.time()
            state = self._encode_window(state, first_frame, last_frame); mark("encode_window")
            vl = pins._build_vocal_lock_latents(pipe, references, actual_num_frames); mark("vocal_lock")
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
        # デコード(別ロック: 次の本の denoise と重なる)と書き出し
        with self.decode_lock, torch.no_grad():
            t3 = time.time()
            mean = torch.tensor(pipe.vae.config.latents_mean, device=DEVICE).view(1, -1, 1, 1, 1)
            std = torch.tensor(pipe.vae.config.latents_std, device=DEVICE).view(1, -1, 1, 1, 1)
            frames_uint8 = self.sol.decode_uint8(lat * std + mean)
            a_mean = torch.tensor(pipe.audio_vae.config.latents_mean, device=DEVICE).view(1, -1, 1)
            a_std = torch.tensor(pipe.audio_vae.config.latents_std, device=DEVICE).view(1, -1, 1)
            audio = pipe.audio_vae.decode(alat * a_std + a_mean, return_dict=False)[0].float().permute(1, 0, 2)
            audio_np = audio[0].cpu().numpy()
            timings["decode_s"] = round(time.time() - t3, 3); mark("decode")
            del lat, alat
        t4 = time.time()
        mux._mux_mp4_ffmpeg(frames_uint8, audio_np, pipe.audio_sampling_rate, C.FPS, out, mute, video_vf or p.video_vf)
        timings["mux_s"] = round(time.time() - t4, 3)
        timings.update(total_s=round(time.time() - t_start, 3), num_frames=int(frames_uint8.shape[0]),
                       peak_vram_gb=max(phase_peaks.values()), phase_peaks_gb=phase_peaks)
        logger.info("ref2va done: %s", timings)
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
        rep = {"transformer_ref": gib(pipe.transformer_ref), "text_encoder": gib(pipe.text_encoder), "vae": gib(pipe.vae),
               "audio_vae": gib(pipe.audio_vae)}
        # Sol: 参照モデル(退避済みなら 0)と、形ごとの高速実行体(nn.Module ではないので属性を走査)
        dec = self.sol._dec
        rep["sol_ref_model"] = gib(dec.model)
        rep["sol_fast_engines"] = round(sum(_obj_cuda_gib(e) for e in dec._engines.values()), 2)
        rep["sum_components"] = round(sum(v for k, v in rep.items()), 2)
        rep.update(allocated=round(torch.cuda.memory_allocated(DEVICE) / 2**30, 2), reserved=round(torch.cuda.memory_reserved(DEVICE) / 2**30, 2))
        return rep

    def warmup(self, out_dir: Path | None = None) -> dict:
        """起動直後に最短クリップを 1 本作って初回コスト(compile の実行・カーネル選択)を払う。本番の最初の 1 本を速くする。"""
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
