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
"""vision tower 7.5s の原因を cProfile(Python 側)と部品ごとの時間で絞る(2026-12-09)。
使い方: venv/bin/python scripts/probe_te_vision2.py <image>"""
import cProfile
import logging
import pstats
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

pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.register_to_config(reference_image_short_edge=prof.ref_short_edge)
pipe.load_components(names=["tokenizer", "processor"])
te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
vis = te.model.visual
refs = [MiniMaxH3ImageReference.from_file(sys.argv[1])]
step = MiniMaxH3Ref2VATextEncoderStep()
vi, *_ = step._gather_vision_features(pipe.processor, refs, pipe.fps)
pv = vi["pixel_values"].to(DEVICE, te.dtype); grid = vi["image_grid_thw"].to(DEVICE)
log.info("qkv weight: %s %s; patch_embed proj: %s", type(vis.blocks[0].attn.qkv).__name__, getattr(vis.blocks[0].attn.qkv.weight, "dtype", None), type(vis.patch_embed.proj).__name__)
with torch.no_grad():
    vis(pv, grid_thw=grid); torch.cuda.synchronize()
    # 部品ごと
    times = {}
    def hook(name):
        def pre(m, a): torch.cuda.synchronize(); times[name] = time.time()
        def post(m, a, o): torch.cuda.synchronize(); times[name] = round(time.time() - times[name], 4)
        return pre, post
    hs = []
    for name, m in [("patch_embed", vis.patch_embed), ("pos_embed", vis.pos_embed), ("rotary", vis.rotary_pos_emb), ("block0", vis.blocks[0]),
                    ("block0.attn", vis.blocks[0].attn), ("block0.attn.qkv", vis.blocks[0].attn.qkv), ("block0.mlp", vis.blocks[0].mlp), ("block1", vis.blocks[1]),
                    ("merger", vis.merger), ("deepstack0", vis.deepstack_merger_list[0])]:
        pre, post = hook(name); hs.append(m.register_forward_pre_hook(pre)); hs.append(m.register_forward_hook(post))
    torch.cuda.synchronize(); t = time.time(); vis(pv, grid_thw=grid); torch.cuda.synchronize(); total = time.time() - t
    log.info("parts (total %.3fs): %s", total, times)
    for h in hs: h.remove()
    # cProfile
    pr = cProfile.Profile(); pr.enable(); vis(pv, grid_thw=grid); torch.cuda.synchronize(); pr.disable()
    st = pstats.Stats(pr); st.sort_stats("cumulative")
    import io
    buf = io.StringIO(); st.stream = buf; st.print_stats(30); log.info("cProfile cumulative:\n%s", buf.getvalue()[:6000])
    buf = io.StringIO(); st.stream = buf; st.sort_stats("tottime").print_stats(20); log.info("cProfile tottime:\n%s", buf.getvalue()[:5000])
log.info("RESULT")
