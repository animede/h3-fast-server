"""h3-fast-engine の本体: 固定の形で全部を常駐させ、ref2va(参照画像 + 音声の固定)を 1 本数秒で返す。

移植元 diffusers-movie-server の generate_ref2va(docs/port-notes-generate_ref2va.txt)から、モード切替・VRAM 級ごとの分岐・
モデルの出し入れを外したもの。起動時(`load`)に TE / transformer_ref / VAE / Sol を載せ、以後は動かさない。
"""
from __future__ import annotations

import logging
import threading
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
            timings["text_encode_s"] = round(time.time() - t_start, 3)
            # 参照の符号化(latent cache)、先頭・末尾固定の符号化、音声の固定
            t1 = time.time()
            state, _ = P._ref2va_encode_references(pipe, state)
            pins.set_request_first_frame(first_frame, last_frame)
            pins._build_frame0_pin_latents(pipe, state)
            vl = pins._build_vocal_lock_latents(pipe, references, actual_num_frames)
            if vl is not None:
                state.set("audio_latents", vl)
            _, state = MiniMaxH3Ref2VAPrepareLayoutStep()(pipe, state)
            _, state = MiniMaxH3PrepareConditionLatentsStep()(pipe, state)
            _, state = MiniMaxH3PrepareLatentsStep()(pipe, state)
            _, state = MiniMaxH3Ref2VAPrepareLatentsStep()(pipe, state)
            orig_rows = pins._inflate_vocal_lock_condition_rows(state, state.get("num_audio_latents"), pipe.audio_channels) if vl is not None else None
            pins._apply_frame0_pin(pipe, state)
            _, state = P._make_set_timesteps_step()(pipe, state)
            pins._apply_last_pin(pipe, state)
            timings["prepare_s"] = round(time.time() - t1, 3)
            # デノイズ
            t2 = time.time(); step_times: list[float] = []
            denoise = MiniMaxH3Ref2VADenoiseStep(); orig_loop = denoise.loop_step

            def timed(components, bstate, i, t):
                ts = time.time(); r = orig_loop(components, bstate, i=i, t=t); step_times.append(time.time() - ts); return r

            denoise.loop_step = timed
            _, state = denoise(pipe, state)
            if orig_rows is not None:
                pins._restore_vocal_lock_condition_rows(state, orig_rows)
            pins._restore_frame0_pin(state)
            _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
            torch.cuda.synchronize(DEVICE)
            timings["denoise_s"] = round(time.time() - t2, 3); timings["step_times_s"] = [round(x, 3) for x in step_times]
            lat, alat = state.get("latents"), state.get("audio_latents")
            peak = torch.cuda.max_memory_allocated() / 1e9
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
            timings["decode_s"] = round(time.time() - t3, 3)
            del lat, alat
        t4 = time.time()
        mux._mux_mp4_ffmpeg(frames_uint8, audio_np, pipe.audio_sampling_rate, C.FPS, out, mute, video_vf or p.video_vf)
        timings["mux_s"] = round(time.time() - t4, 3)
        timings.update(total_s=round(time.time() - t_start, 3), num_frames=int(frames_uint8.shape[0]), peak_vram_gb=round(peak, 2))
        logger.info("ref2va done: %s", timings)
        return {"mp4_path": str(out), **timings}


def _gpu() -> dict:
    return {"allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2), "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
