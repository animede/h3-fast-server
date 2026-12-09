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
"""Sol 実行体の T(クリップ長)を変えたときの構築時間(2026-12-09)。352×640 で T=52(7.29s)/71(10s)/106(15s)。
1 回目は JIT 込み、2 回目は同プロセスの再構築。別プロセスで再実行すれば Triton のディスクキャッシュの効きが分かる。
使い方: venv/bin/python scripts/probe_sol_t.py [T ...]"""
import sys
import time

import torch
from huggingface_hub import snapshot_download

DEV = torch.device("cuda:0")
BF16 = torch.bfloat16
TS = [int(a) for a in sys.argv[1:]] or [52, 71, 106]
H, W = 22, 40

repo = snapshot_download("Efficient-Large-Model/Sol-H3-VAE")
sys.path.insert(0, f"{repo}/code")
from sol_h3_vae import SolH3VAEDecoder  # noqa: E402
from sol_h3_vae.fast import NonCausalFast3  # noqa: E402

snap = snapshot_download("MiniMaxAI/MiniMax-H3", allow_patterns=["vae/config.json"])
dec = SolH3VAEDecoder(f"{snap}/vae/config.json", f"{repo}/sol_h3_vae.safetensors", engine="fast", device=DEV, max_engines=1)
for T in TS:
    for rnd in range(2):
        while dec._engines:
            dec._engines.popitem(last=False)
        torch.cuda.synchronize(DEV); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(DEV)
        a0 = torch.cuda.memory_allocated(DEV); t0 = time.time()
        with torch.inference_mode(False), torch.no_grad():
            dec._engines[(T, H, W)] = NonCausalFast3(dec.model, T, H, W, cuda_graph=False)
            dec.decode_rgb_uint8(torch.zeros(1, T, 24, H, W, device=DEV, dtype=BF16))
        torch.cuda.synchronize(DEV); t1 = time.time()
        with torch.no_grad():
            dec.decode_rgb_uint8(torch.zeros(1, T, 24, H, W, device=DEV, dtype=BF16))
        torch.cuda.synchronize(DEV); t2 = time.time()
        print(f"RESULT T={T} ({H}x{W}) round {rnd}: build+first decode {t1 - t0:.2f}s, decode {t2 - t1:.2f}s, "
              f"engine {(torch.cuda.memory_allocated(DEV) - a0) / 1e9:.2f} GB, peak {torch.cuda.max_memory_allocated(DEV) / 1e9:.2f} GB", flush=True)
print("DONE", flush=True)
