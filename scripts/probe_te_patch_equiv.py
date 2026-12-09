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
"""patch_embed の Linear 置き換えが参照プレフィックスの埋め込み(hidden_states[te_layer])に与える差と時間(2026-12-09)。"""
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
from diffusers import ModularPipeline  # noqa: E402
from diffusers.modular_pipelines import PipelineState  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.register_to_config(reference_image_short_edge=prof.ref_short_edge)
pipe.load_components(names=["tokenizer", "processor"])
te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
pipe.text_encoder = te
te_stream._apply_te_diet(te)
te_stream.apply_te_stream(te, window=prof.te_stream_window, min_free_ram_gb=5.0)
from h3fast.prompt import _te_encoder_layer_for  # noqa: E402
te_layer = _te_encoder_layer_for(pipe)

state = PipelineState()
state.set("references", [MiniMaxH3ImageReference.from_file(sys.argv[1])])
for k, v in (("prompt", "x"), ("height", 480), ("width", 640), ("num_frames", 175), ("num_inference_steps", 2), ("output_type", "pt"),
             ("generator", torch.Generator(device="cpu").manual_seed(0)), ("attention_kwargs", None), ("latents", None), ("audio_latents", None)):
    state.set(k, v)
_, state = MiniMaxH3Ref2VASetupStep()(pipe, state)
refs = state.get("normalized_references")
step = MiniMaxH3Ref2VATextEncoderStep()
vi, ic, vc, vts = step._gather_vision_features(pipe.processor, refs, pipe.fps)
ids, tags = step._build_presentation(pipe.tokenizer, "", refs, ic, vc, vts, text_tag=pipe.text_tag, video_tag=pipe.video_tag)
pv = vi["pixel_values"].to(DEVICE, te.dtype); grid = vi["image_grid_thw"].to(DEVICE)

def prefix():
    inp = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    mm = torch.tensor(pipe.processor.create_mm_token_type_ids([ids]), dtype=torch.long, device=DEVICE)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        out = te.model(input_ids=inp, attention_mask=torch.ones_like(inp), mm_token_type_ids=mm, pixel_values=pv, image_grid_thw=grid,
                       past_key_values=DynamicCache(config=te.model.config), use_cache=True, output_hidden_states=True)
    torch.cuda.synchronize()
    return out.hidden_states[te_layer].float().clone(), time.time() - t

def vis_out():
    with torch.no_grad():
        return te.model.visual(pv, grid_thw=grid).pooler_output.float().clone()

h_conv, t_conv = prefix(); v_conv = vis_out()
h_conv2, _ = prefix()
# 参考: fp32 で畳み込んで bf16 に落とす(bf16 Conv3d とは丸めが違うだけの、もう 1 つの「1 ulp 違い」)
pe = te.model.visual.patch_embed; proj = pe.proj
def _fp32_forward(x):
    return torch.nn.functional.conv3d(x.view(-1, 3, 2, 16, 16).float(), proj.weight.float(), proj.bias.float(), stride=(2, 16, 16)).view(-1, 1152).to(x.dtype)
pe.forward = _fp32_forward
h_f32, _ = prefix(); v_f32 = vis_out()
te_stream._patch_embed_as_linear(te)
h_lin, t_lin = prefix(); v_lin = vis_out()
h_lin2, t_lin2 = prefix()

def cmp(a, b):
    d = (a - b).abs()
    cos_tok = torch.nn.functional.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1)
    return f"max|d| {d.max().item():.4g} mean|d| {d.mean().item():.3g} cos(all) {torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.6f} cos(token) min {cos_tok.min().item():.5f} median {cos_tok.median().item():.6f}"
log.info("vision tower out (|v| mean %.3g): conv vs linear: %s | conv vs fp32conv: %s", v_conv.abs().mean().item(), cmp(v_lin, v_conv), cmp(v_f32, v_conv))
log.info("hidden[%d] (|h| mean %.3g, max %.4g): conv vs conv(再実行): %s", te_layer, h_conv.abs().mean().item(), h_conv.abs().max().item(), cmp(h_conv2, h_conv))
log.info("hidden[%d]: conv vs linear: %s", te_layer, cmp(h_lin, h_conv))
log.info("hidden[%d]: conv vs fp32conv: %s", te_layer, cmp(h_f32, h_conv))
log.info("hidden[%d]: linear vs fp32conv: %s", te_layer, cmp(h_lin, h_f32))
log.info("RESULT prefix tokens %d: conv %.2fs -> linear %.2fs / %.2fs", len(ids), t_conv, t_lin, t_lin2)
