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
"""ref2va の参照プレフィックスの符号化(781 トークンで 10.7s)の内訳(2026-12-09)。
TE(Qwen3-VL 32B、bnb 4bit、51 層、LM 層は pinned ホストから窓付きストリーム)だけを engine と同じ手順で作り、
(a) processor、(b) vision tower 単体、(c) LM の層ごとの時間(待ち vs 計算)、(d) 窓の幅・ストリーム無しとの比較 を測る。
使い方: venv/bin/python scripts/probe_te_prefix.py <image> [window,...]"""
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("probe")
from h3fast import config as C  # noqa: E402

prof = C.PROFILES["32gb-blackwell"]
C.apply_env_defaults(prof)
from h3fast import te_stream  # noqa: E402

DEVICE = torch.device("cuda:0")
image = Path(sys.argv[1])
windows = [int(v) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["2", "8", "0"])]  # 0 = ストリーム無し(全層 GPU)

from diffusers import ModularPipeline  # noqa: E402
from diffusers.modular_pipelines import PipelineState  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.register_to_config(reference_image_short_edge=prof.ref_short_edge)
pipe.load_components(names=["tokenizer", "processor"])
t0 = time.time()
te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
pipe.text_encoder = te
te_stream._apply_te_diet(te)
log.info("TE loaded in %.1fs. visual dtype=%s device=%s params=%.2fM; LM layers=%d; GPU %.2fGB", time.time() - t0,
         next(te.model.visual.parameters()).dtype, next(te.model.visual.parameters()).device,
         sum(p.numel() for p in te.model.visual.parameters()) / 1e6, len(te.model.language_model.layers),
         torch.cuda.memory_allocated() / 1e9)

# 参照の正規化(短辺 768)
state = PipelineState()
state.set("references", [MiniMaxH3ImageReference.from_file(str(image))])
for k, v in (("prompt", "x"), ("height", 480), ("width", 640), ("num_frames", 175), ("num_inference_steps", 2), ("output_type", "pt"),
             ("generator", torch.Generator(device="cpu").manual_seed(0)), ("attention_kwargs", None), ("latents", None), ("audio_latents", None)):
    state.set(k, v)
try:
    _, state = MiniMaxH3Ref2VASetupStep()(pipe, state)
    refs = state.get("normalized_references")
except Exception as e:  # noqa: BLE001
    log.warning("SetupStep failed (%s); using raw reference", e)
    refs = state.get("references")
step = MiniMaxH3Ref2VATextEncoderStep()
t = time.time()
vision_inputs, img_counts, vid_counts, vid_ts = step._gather_vision_features(pipe.processor, refs, pipe.fps)
log.info("(a) processor: %.3fs; pixel_values %s grid %s image tokens %s", time.time() - t, tuple(vision_inputs["pixel_values"].shape),
         vision_inputs["image_grid_thw"].tolist(), img_counts)
prefix_ids, prefix_tags = step._build_presentation(pipe.tokenizer, "", refs, img_counts, vid_counts, vid_ts, text_tag=pipe.text_tag, video_tag=pipe.video_tag)
log.info("prefix tokens: %d", len(prefix_ids))

pv = vision_inputs["pixel_values"].to(DEVICE, te.dtype); grid = vision_inputs["image_grid_thw"].to(DEVICE)
with torch.no_grad():
    for i in range(3):
        torch.cuda.synchronize(); t = time.time()
        vis = te.model.visual(pv, grid_thw=grid)
        torch.cuda.synchronize(); log.info("(b) vision tower run %d: %.3fs", i, time.time() - t)

from transformers.cache_utils import DynamicCache  # noqa: E402

layers = te.model.language_model.layers
layer_t = [0.0] * len(layers)
def _mk(i):
    def pre(_m, _a):
        torch.cuda.synchronize(); layer_t[i] = time.time()
    def post(_m, _a, _o):
        torch.cuda.synchronize(); layer_t[i] = time.time() - layer_t[i]
    return pre, post
hooks = []
for i, l in enumerate(layers):
    pre, post = _mk(i); hooks.append(l.register_forward_pre_hook(pre)); hooks.append(l.register_forward_hook(post))

def run_prefix(tag):
    prefix_input = torch.tensor([prefix_ids], dtype=torch.long, device=DEVICE)
    mm = torch.tensor(pipe.processor.create_mm_token_type_ids([prefix_ids]), dtype=torch.long, device=DEVICE)
    cache = DynamicCache(config=te.model.config)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        out = te.model(input_ids=prefix_input, attention_mask=torch.ones_like(prefix_input), mm_token_type_ids=mm, pixel_values=pv,
                       image_grid_thw=grid, past_key_values=cache, use_cache=True, output_hidden_states=True)
    torch.cuda.synchronize(); dt = time.time() - t
    log.info("(c) %s: prefix forward %.3fs; layers sum %.3fs (first %.3f, median %.3f, max %.3f); peak %.2fGB", tag, dt, sum(layer_t),
             layer_t[0], sorted(layer_t)[len(layer_t) // 2], max(layer_t), torch.cuda.max_memory_allocated() / 1e9)
    del out, cache
    return dt

res = {}
for w in windows:
    if w > 0:
        if getattr(te, "_te_stream_applied", False):
            te._te_streamer.window = w   # 窓の幅だけ変える(同じ streamer)
        else:
            te_stream.apply_te_stream(te, window=w, min_free_ram_gb=5.0)
        tag = f"stream window={w}"
    else:
        if getattr(te, "_te_stream_applied", False):
            # ストリームを外す: 全層を GPU に戻し、forward を元に戻す
            st = te._te_streamer
            for i, snap in enumerate(st.cpu_snap):
                for owner, attr, cpu in snap:
                    st._set(owner, attr, cpu.to(DEVICE))
            for l in layers:
                l._forward_pre_hooks.clear(); l._forward_hooks.clear()
            for i, l in enumerate(layers):
                pre, post = _mk(i); l.register_forward_pre_hook(pre); l.register_forward_hook(post)
            te.model.language_model.forward = type(te.model.language_model).forward.__get__(te.model.language_model)
            te._te_stream_applied = False
        tag = "no stream (all on GPU)"
    log.info("---- %s: GPU %.2fGB", tag, torch.cuda.memory_allocated() / 1e9)
    torch.cuda.reset_peak_memory_stats()
    times = [run_prefix(tag) for _ in range(3)]
    res[tag] = times
log.info("RESULT %s", {k: [round(x, 2) for x in v] for k, v in res.items()})
