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
"""TE vision tower の patch_embed(Conv3d、stride = kernel)が 7〜14s かかる件。cuDNN の経路と、等価な Linear への置き換えを比べる(2026-12-09)。"""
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
DEVICE = torch.device("cuda:0")
from diffusers import ModularPipeline  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

log.info("cudnn: enabled=%s benchmark=%s version=%s deterministic=%s; torch %s", torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark,
         torch.backends.cudnn.version(), torch.backends.cudnn.deterministic, torch.__version__)
pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.register_to_config(reference_image_short_edge=prof.ref_short_edge)
pipe.load_components(names=["tokenizer", "processor"])
te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
vis = te.model.visual
pe = vis.patch_embed
refs = [MiniMaxH3ImageReference.from_file(sys.argv[1])]
step = MiniMaxH3Ref2VATextEncoderStep()
vi, *_ = step._gather_vision_features(pipe.processor, refs, pipe.fps)
pv = vi["pixel_values"].to(DEVICE, te.dtype)
log.info("patch_embed: %s weight %s %s; input %s", pe.proj, tuple(pe.proj.weight.shape), pe.proj.weight.dtype, tuple(pv.shape))

def timed(fn, n=3, tag=""):
    outs = []
    for i in range(n):
        torch.cuda.synchronize(); t = time.time(); o = fn(); torch.cuda.synchronize(); outs.append(time.time() - t)
    log.info("%s: %s", tag, [round(x, 4) for x in outs])
    return o

with torch.no_grad():
    ref = timed(lambda: pe(pv), tag="conv3d as-is (cudnn)")
    torch.backends.cudnn.enabled = False
    o2 = timed(lambda: pe(pv), tag="conv3d cudnn disabled")
    torch.backends.cudnn.enabled = True
    log.info("cudnn off vs on: max|diff| %.4g", (o2.float() - ref.float()).abs().max().item())
    # 等価な Linear
    W = pe.proj.weight.reshape(pe.proj.weight.shape[0], -1)   # (1152, 3*2*16*16)
    b = pe.proj.bias
    lin = lambda: torch.nn.functional.linear(pv, W, b)   # pv は (N, 1536)、view(-1, C, T, P, P) と同じ並び
    o3 = timed(lin, tag="linear equivalent")
    log.info("linear vs conv: max|diff| %.4g, mean|diff| %.4g, ref mean|x| %.4g", (o3.float() - ref.float()).abs().max().item(),
             (o3.float() - ref.float()).abs().mean().item(), ref.float().abs().mean().item())
    # fp32 の畳み込み(参考)
    o4 = timed(lambda: pe.proj(pv.view(-1, 3, 2, 16, 16).float().contiguous()).view(-1, 1152) if False else torch.nn.functional.conv3d(pv.view(-1, 3, 2, 16, 16).float(), pe.proj.weight.float(), pe.proj.bias.float(), stride=(2, 16, 16)).view(-1, 1152), tag="conv3d fp32")
    log.info("fp32 conv vs bf16 conv: max|diff| %.4g", (o4 - ref.float()).abs().max().item())
    # channels_last_3d の bf16
    o5 = timed(lambda: torch.nn.functional.conv3d(pv.view(-1, 3, 2, 16, 16).contiguous(memory_format=torch.channels_last_3d), pe.proj.weight.contiguous(memory_format=torch.channels_last_3d), pe.proj.bias, stride=(2, 16, 16)).reshape(-1, 1152), tag="conv3d bf16 channels_last_3d")
log.info("RESULT")
