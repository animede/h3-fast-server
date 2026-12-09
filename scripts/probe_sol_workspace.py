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
"""vram_timeshare の部品の検証(2026-12-09): Sol 実行体の作業領域を解放 → 再確保しても出力がビット一致するか、解放量、再確保の時間。"""
import json
import sys
import time
import types
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h3fast import config as C  # noqa: E402

prof = C.PROFILES["32gb-blackwell"]
C.apply_env_defaults(prof)
from h3fast import sol  # noqa: E402

DEV = torch.device("cuda:0")
cfg = json.loads(Path(snapshot_download("MiniMaxAI/MiniMax-H3", allow_patterns=["vae/config.json"]), "vae/config.json").read_text())
vae_config = types.SimpleNamespace(latents_mean=cfg["latents_mean"], latents_std=cfg["latents_std"])
s = sol._SolDecodeVAE(vae_config, DEV)
s.pad_classes = tuple(t for _sec, t in prof.length_classes)
print("resident engines:", list(s._dec._engines), "shared:", s._weights_shared, flush=True)
g = torch.Generator(device=DEV).manual_seed(0)
x = torch.randn(1, 24, 52, 40, 22, device=DEV, generator=g) * 0.5   # 非正規化潜在 (1,24,T,H,W)、常駐は 352×640 = (52,40,22)
with torch.no_grad():
    ref = s.decode_uint8(x)
    a0 = torch.cuda.memory_allocated(DEV)
    freed = s.release_workspace(); torch.cuda.synchronize(DEV)
    a1 = torch.cuda.memory_allocated(DEV)
    t0 = time.time(); dt = s.acquire_workspace(); torch.cuda.synchronize(DEV); t_acq = time.time() - t0
    out = s.decode_uint8(x)
    freed2 = s.release_workspace(); s.acquire_workspace(); out2 = s.decode_uint8(x)
import numpy as np  # noqa: E402
print(f"released {freed:.2f} GB (allocated {a0/1e9:.2f} -> {a1/1e9:.2f} GB), acquire {t_acq*1000:.0f} ms, "
      f"exact after 1st cycle {np.array_equal(ref, out)}, after 2nd {np.array_equal(ref, out2)}, max|diff| {int(np.abs(ref.astype(int)-out2.astype(int)).max())}", flush=True)
# 短いクリップ(T=30 → 級 52 に詰める)と 10 秒級(T=72)
with torch.no_grad():
    y = s.decode_uint8(x[:, :, :30]); print("T=30 -> frames", y.shape[0], "(expected", s._frames_of(30), ")", flush=True)
    x72 = torch.randn(1, 24, 72, 40, 22, device=DEV, generator=g) * 0.5
    t0 = time.time()
    with torch.inference_mode(False):
        s._dec._engines.popitem(last=False); torch.cuda.empty_cache()
        s._dec._get(72, 40, 22)
    print(f"engine (72,22,40) built in {time.time()-t0:.2f}s; resident {list(s._dec._engines)}", flush=True)
    y = s.decode_uint8(x72); print("T=72 -> frames", y.shape[0], flush=True)
print("DONE")
