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
"""段階 A の計測(2026-12-08): 32GB で t2va を通すための 3 点。
1. base transformer(ck-w4a8 キャッシュ)の読み込み・fl2v turbo LoRA・compile の時間と VRAM
2. ref ⇔ base の切替(pinned 退避・復帰)の時間
3. Sol の 2 形目(640×352)の構築時間と、捨てたときに VRAM が戻るか
その上で t2va(352×640 と 640×352、7.29 秒、評価 4 回)を 1 本ずつ回し、各段の時間と mp4 を出す。
使い方: venv/bin/python scripts/probe_stage_a.py <out_dir>   (GPU0 を単独で使う。デモは止めておく)"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("probe")
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-1000/probe_stage_a"); out_dir.mkdir(parents=True, exist_ok=True)

from h3fast import config as C  # noqa: E402
from h3fast.engine import DEVICE, FastEngine, _PinnedPark, _gpu  # noqa: E402

LORA_FILE_BASE = "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
BASE_CACHE_DIR = C.PREQUANT_DIR / "transformer_base_pruned_ck_w4a8"
PROMPTS = {
    "352x640": "A woman in a yellow raincoat walks through a rainy Tokyo alley at night, neon signs reflecting in puddles, "
               "camera slowly tracking beside her. Sound of rain and distant traffic.",
    "640x352": "A red vintage car drives along a coastal road at golden hour, waves crashing on the rocks below, "
               "the camera follows from a low angle. Engine hum and ocean waves.",
}
res: dict = {}


def gpu(tag):
    g = _gpu(); log.info("[%s] %s", tag, g); res[f"gpu_{tag}"] = g; return g


eng = FastEngine(C.PROFILES["32gb-blackwell"])
res["load"] = eng.load()
pipe = eng.pipe
gpu("after_load_ref")

# ---- 2. ref を退避(32GB では同居させない) ----
t0 = time.time(); eng._ref_park.park(); res["ref_park_first_s"] = round(time.time() - t0, 2)
gpu("ref_parked")

# ---- 1. base の読み込み ----
from huggingface_hub import hf_hub_download  # noqa: E402

from h3fast import lora, quant  # noqa: E402

t0 = time.time()
snapshot = quant.pruned_snapshot_dir(C.PRUNED_REPO, weights=False)
base = quant.load_pruned_ref_from_cache(BASE_CACHE_DIR, snapshot, DEVICE, 256, quant="ck-w4a8")
res["base_load_s"] = round(time.time() - t0, 1); gpu("base_loaded")
t0 = time.time()
lora_path = hf_hub_download(C.LORA_REPO, LORA_FILE_BASE)
saved = lora.H3_TURBO_LORA_SCALE_RAW   # base は metadata の scale(fl2v 768p)をそのまま使う(env の 0.05 は ref2v 用)
lora.H3_TURBO_LORA_SCALE_RAW = ""
scale = lora.resolve_turbo_lora_scale(lora.detect_turbo_lora_format(lora_path), lora_path)
lora.H3_TURBO_LORA_SCALE_RAW = saved
n = lora.apply_diffusers_turbo_lora(base, lora_path, scale)
base.set_attention_backend(eng.p.attn_backend)
res["base_lora"] = {"layers": n, "scale": scale, "apply_s": round(time.time() - t0, 1)}
t0 = time.time(); quant.compile_transformer_blocks(base); res["base_compile_setup_s"] = round(time.time() - t0, 1)
pipe.transformer = base
gpu("base_ready")

# ---- 2. 切替時間(pinned 退避・復帰) ----
base_park = _PinnedPark("transformer", base)
t0 = time.time(); base_park.park(); res["base_park_first_s"] = round(time.time() - t0, 2)
t0 = time.time(); base_park.restore(); res["base_restore_s"] = round(time.time() - t0, 2)
t0 = time.time(); base_park.park(); res["base_park_s"] = round(time.time() - t0, 2)
t0 = time.time(); eng._ref_park.restore(); res["ref_restore_s"] = round(time.time() - t0, 2)
t0 = time.time(); eng._ref_park.park(); res["ref_park_s"] = round(time.time() - t0, 2)
t0 = time.time(); base_park.restore(); res["base_restore2_s"] = round(time.time() - t0, 2)
gpu("base_restored")
(out_dir / "probe_stage_a.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

# ---- 3. Sol の 2 形目(fp32 本体は prewarm 後に CPU へ降りているので、構築の間だけ GPU へ戻す) ----
dec = eng.sol._dec
T = eng.p.sol_pad_t
dec.max_engines = 2
a0 = torch.cuda.memory_allocated()
t0 = time.time(); dec.model.to(DEVICE); torch.cuda.synchronize(); res["sol_model_to_gpu_s"] = round(time.time() - t0, 2)
res["sol_model_gb"] = round((torch.cuda.memory_allocated() - a0) / 1e9, 2)
a1 = torch.cuda.memory_allocated()
t0 = time.time()
with torch.inference_mode(False), torch.no_grad():
    dec._get(T, 22, 40)   # 640×352 → 潜在 (H, W) = (22, 40)
    dec.decode_rgb_uint8(torch.zeros(1, T, 24, 22, 40, device=DEVICE, dtype=torch.bfloat16))
torch.cuda.synchronize()
res["sol_landscape_build_s"] = round(time.time() - t0, 1)
res["sol_landscape_gb"] = round((torch.cuda.memory_allocated() - a1) / 1e9, 2)
dec.model.to("cpu"); torch.cuda.synchronize(); torch.cuda.empty_cache()
res["sol_engines"] = [list(k) for k in dec._engines]
gpu("sol_two_engines")
# 捨てて戻るか
dec._engines.popitem(last=False); torch.cuda.synchronize(); torch.cuda.empty_cache()
res["sol_after_pop_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
dec.model.to(DEVICE)
with torch.inference_mode(False), torch.no_grad():
    t0 = time.time(); dec._get(T, 40, 22); res["sol_portrait_rebuild_s"] = round(time.time() - t0, 2)
dec.model.to("cpu"); torch.cuda.synchronize(); torch.cuda.empty_cache()
gpu("sol_rebuilt")
(out_dir / "probe_stage_a.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

# ---- t2va を 1 本ずつ ----
from diffusers.modular_pipelines import PipelineState  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3NoKeyframeAnchorsStep, MiniMaxH3PrepareLatentsStep, MiniMaxH3PrepareLayoutStep, MiniMaxH3SetTimestepsStep,
)
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep  # noqa: E402

from h3fast import mux  # noqa: E402

pipe.scheduler.set_shift(6.0)   # fl2v 768p の蒸留 LoRA は映像 shift 6(movie-server の H3_TURBO_VIDEO_SHIFT_BASE)


def t2va(prompt: str, width: int, height: int, seconds: float, seed: int, steps: int, out: Path) -> dict:
    tm: dict = {}
    num_frames = C.seconds_to_num_frames(seconds, eng.p)
    with torch.no_grad():
        state = PipelineState()
        for k, v in (("prompt", prompt), ("height", height), ("width", width), ("num_frames", num_frames),
                     ("generator", torch.Generator(device="cpu").manual_seed(seed)), ("num_inference_steps", steps),
                     ("output_type", "pt"), ("attention_kwargs", None), ("latents", None), ("audio_latents", None)):
            state.set(k, v)
        t0 = time.time(); _, state = MiniMaxH3TextEncoderStep()(pipe, state); torch.cuda.synchronize(); tm["text_encode_s"] = round(time.time() - t0, 3)
        t0 = time.time()
        for step in (MiniMaxH3NoKeyframeAnchorsStep(), MiniMaxH3PrepareLayoutStep(), MiniMaxH3PrepareLatentsStep(), MiniMaxH3SetTimestepsStep()):
            _, state = step(pipe, state)
        tm["prepare_s"] = round(time.time() - t0, 3)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); steps_t: list = []
        den = MiniMaxH3DenoiseStep(); orig = den.loop_step

        def timed(components, bstate, i, t):
            ts = time.time(); r = orig(components, bstate, i=i, t=t); torch.cuda.synchronize(); steps_t.append(round(time.time() - ts, 3)); return r

        den.loop_step = timed
        _, state = den(pipe, state)
        _, state = MiniMaxH3AfterDenoiseStep()(pipe, state)
        torch.cuda.synchronize(); tm["denoise_s"] = round(time.time() - t0, 3); tm["step_times_s"] = steps_t
        tm["peak_denoise_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        lat, alat = state.get("latents"), state.get("audio_latents")
        t0 = time.time()
        mean = torch.tensor(pipe.vae.config.latents_mean, device=DEVICE).view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=DEVICE).view(1, -1, 1, 1, 1)
        frames = eng.sol.decode_uint8(lat * std + mean)
        a_mean = torch.tensor(pipe.audio_vae.config.latents_mean, device=DEVICE).view(1, -1, 1)
        a_std = torch.tensor(pipe.audio_vae.config.latents_std, device=DEVICE).view(1, -1, 1)
        audio = pipe.audio_vae.decode(alat * a_std + a_mean, return_dict=False)[0].float().permute(1, 0, 2)[0].cpu().numpy()
        tm["decode_s"] = round(time.time() - t0, 3)
    t0 = time.time(); mux._mux_mp4_ffmpeg(frames, audio, pipe.audio_sampling_rate, C.FPS, out, False, None); tm["mux_s"] = round(time.time() - t0, 3)
    tm["num_frames"] = int(frames.shape[0]); tm["total_s"] = round(sum(v for k, v in tm.items() if k.endswith("_s") and k != "step_times_s"), 3)
    return tm


res["t2va"] = {}
for canvas, prompt in PROMPTS.items():
    w, h = (int(v) for v in canvas.split("x"))
    for i, steps in enumerate((5, 5, 4)):   # 評価 4 回を 2 本(1 本目は compile の暖機)、評価 3 回を 1 本
        tag = f"{canvas}_s{steps - 1}_{i}"
        log.info("=== t2va %s", tag)
        try:
            res["t2va"][tag] = t2va(prompt, w, h, 7.29, 1001 + i, steps, out_dir / f"t2va_{tag}.mp4")
        except Exception as exc:  # noqa: BLE001 - 1 本の失敗で計測を止めない
            log.exception("%s failed", tag); res["t2va"][tag] = {"error": str(exc)[:300]}
        log.info("%s: %s", tag, res["t2va"][tag])
        (out_dir / "probe_stage_a.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
gpu("end")
(out_dir / "probe_stage_a.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
log.info("done -> %s", out_dir)
