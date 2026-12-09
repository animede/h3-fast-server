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
"""末尾固定の静止 22 コマ符号化(2.9s、一時 +10GB)を減らす: VAE の符号化はチャンク(17 コマ)ごとに独立で、末尾 2 潜在は
「静止 17 コマ 1 チャンクの先頭 2 潜在」と同じはず。さらに因果なら 5 コマの直接符号化でも同じはず。それを実測で確かめる(2026-12-09)。
使い方: venv/bin/python scripts/probe_last_pin.py [W H]"""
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
W, H = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (640, 480)
from diffusers import ModularPipeline  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402

pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.load_components(names=["vae"], dtype=torch.float32)
vae = pipe.vae.to(torch.float16).to(DEVICE)
_orig_encode = vae.encode
def _fp16_autocast_encode(sample, *a, **k):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=sample.is_cuda):
        return _orig_encode(sample, *a, **k)
vae.encode = _fp16_autocast_encode
log.info("vae: clip_length=%s token_drop=%s temporal=%s tiling=%s; GPU %.2fGB", vae.config.clip_length, vae.config.token_drop,
         vae.temporal_compression_ratio, vae.use_tiling, torch.cuda.memory_allocated() / 1e9)

torch.manual_seed(0)
img = (torch.rand(1, 3, 1, H, W, device=DEVICE) * 255).to(torch.uint8)   # 静止画(乱数でよい。パターンは関係ない)
def static(n):
    return img.repeat(1, 1, n, 1, 1)

def timed(fn, tag):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t = time.time(); out = fn(); torch.cuda.synchronize(); dt = time.time() - t
    log.info("%s: %.3fs, peak +%.2fGB, out %s", tag, dt, (torch.cuda.max_memory_allocated() - base) / 1e9, tuple(out.shape))
    return out

def dist(a, b, tag):
    a, b = a.float(), b.float()
    log.info("  %s: max|d| %.4g mean|d| %.3g (|a| mean %.3g) %s", tag, (a - b).abs().max().item(), (a - b).abs().mean().item(), a.abs().mean().item(),
             "BIT-EXACT" if torch.equal(a, b) else "")

with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
    x22 = (static(22).float() - 127.5) / 127.5   # 正規化の係数は無関係(同じ入力で比べるだけ)。実際の pixel_mean/std は encode_vae_condition が使う
    x17 = x22[:, :, :17]; x5 = x22[:, :, :5]
    for _ in range(2): vae._encode(x5)   # warmup
    m22 = timed(lambda: vae._encode(x22), "_encode(22 コマ)")       # (1, 2C, 7, h, w) 現行
    m17 = timed(lambda: vae._encode(x17), "_encode(17 コマ)")       # 5 潜在
    m5 = timed(lambda: vae._encode(x5), "_encode(5 コマ、内部で 17 に詰める)")   # 2 潜在
    c5 = timed(lambda: vae._encode_clip(x5), "_encode_clip(5 コマ、詰めない)")
    dist(m22[:, :, -2:], m5, "22 の末尾 2 vs 5(詰め)")
    dist(m22[:, :, -2:], m17[:, :, :2], "22 の末尾 2 vs 17 の先頭 2")
    dist(m22[:, :, -2:], c5[:, :, :2], "22 の末尾 2 vs _encode_clip(5) の先頭 2")
    dist(m22[:, :, :2], m22[:, :, -2:], "22 の先頭 2 vs 末尾 2(チャンク独立の確認)")
# 実際の経路(encode_vae_condition: 正規化 + posterior サンプル seed 42 + fp16 丸め)
with torch.no_grad():
    z22 = timed(lambda: encode_vae_condition(vae, static(22), pipe.pixel_mean, pipe.pixel_std, pipe.keyframe_encode_seed), "encode_vae_condition(22)")
    z5 = timed(lambda: encode_vae_condition(vae, static(5), pipe.pixel_mean, pipe.pixel_std, pipe.keyframe_encode_seed), "encode_vae_condition(5)")
    dist(z22[:, :, -2:], z5, "condition: 22 の末尾 2 vs 5(posterior のノイズが別の位置になる分だけ違うはず)")
    # 同じノイズを再現: 7 潜在の形で randn を引いて末尾 2 を使う
    from diffusers.utils.torch_utils import randn_tensor
    g = torch.Generator(device=DEVICE).manual_seed(pipe.keyframe_encode_seed)
    n7 = randn_tensor(z22.shape, generator=g, device=DEVICE, dtype=torch.float32)
    g = torch.Generator(device=DEVICE).manual_seed(pipe.keyframe_encode_seed)
    n2 = randn_tensor(z5.shape, generator=g, device=DEVICE, dtype=torch.float32)
    log.info("  randn 7 潜在の末尾 2 == randn 2 潜在? %s; 7 の先頭 2 == 2? %s", torch.equal(n7[:, :, -2:], n2), torch.equal(n7[:, :, :2], n2))
log.info("RESULT1")

# ---- 実装(pins._encode_static_last_latents)の検証: 従来の encode_vae_condition(22)[-2:] と比べる ----
from h3fast import pins  # noqa: E402
with torch.no_grad():
    ref = encode_vae_condition(vae, static(22), pipe.pixel_mean, pipe.pixel_std, pipe.keyframe_encode_seed)[:, :, -2:]
    for mode in ("exact", "clip"):
        pins.LAST_PIN_ENCODE = mode
        out = timed(lambda: pins._encode_static_last_latents(vae, img, pipe.pixel_mean, pipe.pixel_std, pipe.keyframe_encode_seed), f"pins {mode}")
        dist(ref, out, f"従来 22 コマの末尾 2 vs pins {mode}")
log.info("RESULT2")
