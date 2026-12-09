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
"""Sol 実行体の再構築を fp32 本体の転送なしで行う実験(段階 A・課題 1: 再構築ピーク 31.2GB)。

考え: 高速実行体(NonCausalFast3)は構築時に本体の重みを bf16 で自前コピーし、形 (T,H,W) に依存するのは作業領域と
幾何だけ。そこで最初の構築が済んだら、本体の attention / FF の重みの .data を実行体の bf16 テンソルへ差し替える
(= 本体を bf16 混在のまま GPU に常駐。.to(BF16).contiguous() は同じテンソルを返すので以後の構築はコピーなし)。
w1 だけは実行体側が interleave した並びなので共有できず、別に bf16 のコピーを持つ(その分の常駐増を測る)。

計測: 基準(fp32 本体から構築)と差し替え後の構築で、uint8 出力の一致・構築時間・メモリ(常駐/ピーク)。
"""
from __future__ import annotations

import sys
import time

import torch
from huggingface_hub import snapshot_download

DEV = torch.device("cuda:0")
BF16 = torch.bfloat16
SHAPES = [(52, 22, 40), (52, 40, 22)]


def gb(x):
    return round(x / 1e9, 2)


def mem(tag):
    torch.cuda.synchronize(DEV)
    print(f"  [{tag}] allocated {gb(torch.cuda.memory_allocated(DEV))} GB  peak {gb(torch.cuda.max_memory_allocated(DEV))} GB", flush=True)


def build(dec, key, NonCausalFast3):
    torch.cuda.reset_peak_memory_stats(DEV)
    a0 = torch.cuda.memory_allocated(DEV)
    t0 = time.time()
    with torch.inference_mode(False), torch.no_grad():
        eng = NonCausalFast3(dec.model, *key, cuda_graph=False)
        dec._engines[key] = eng
        dec.decode_rgb_uint8(torch.zeros(1, key[0], 24, key[1], key[2], device=DEV, dtype=BF16))
    torch.cuda.synchronize(DEV)
    dt = time.time() - t0
    print(f"  build {key}: {dt:.2f}s  +{gb(torch.cuda.memory_allocated(DEV) - a0)} GB resident, "
          f"peak during build {gb(torch.cuda.max_memory_allocated(DEV))} GB", flush=True)
    return eng


def pop_all(dec):
    while dec._engines:
        dec._engines.popitem(last=False)
    torch.cuda.synchronize(DEV); torch.cuda.empty_cache()


def tensor_bytes(ts):
    seen, total = set(), 0
    for t in ts:
        if isinstance(t, torch.Tensor) and t.is_cuda and t.data_ptr() not in seen:
            seen.add(t.data_ptr()); total += t.numel() * t.element_size()
    return total


def main():
    repo = snapshot_download("Efficient-Large-Model/Sol-H3-VAE")
    sys.path.insert(0, f"{repo}/code")
    from sol_h3_vae import SolH3VAEDecoder
    from sol_h3_vae.fast import NonCausalFast3

    snap = snapshot_download("MiniMaxAI/MiniMax-H3", allow_patterns=["vae/config.json"])
    dec = SolH3VAEDecoder(f"{snap}/vae/config.json", f"{repo}/sol_h3_vae.safetensors", engine="fast", device=DEV, max_engines=2)
    model = dec.model
    mem("fp32 model on GPU")
    g = torch.Generator(device=DEV).manual_seed(0)
    zs = {k: torch.randn(1, k[0], 24, k[1], k[2], device=DEV, generator=g).to(BF16) for k in SHAPES}

    # --- 基準: fp32 本体から構築 ---------------------------------------------------------------------------
    print("== baseline builds (fp32 model on GPU)")
    ref_out = {}
    for k in SHAPES:
        eng = build(dec, k, NonCausalFast3)
        with torch.no_grad():
            ref_out[k] = dec.decode_rgb_uint8(zs[k]).clone()
        lw_bytes = tensor_bytes([t for d in eng.lw for t in d.values()] + [eng._A, eng._c, eng._whead_bf, eng.whead, eng.g0, eng.ln_w, eng.ln_b, eng.bhead])
        w1_bytes = tensor_bytes([d["w1"] for d in eng.lw] + [d["b1"] for d in eng.lw])
        print(f"  engine {k}: weights {gb(lw_bytes)} GB (of which w1 interleaved {gb(w1_bytes)} GB)")
        pop_all(dec)
    mem("after baseline, no engines")

    # --- 差し替え: 本体の重みを実行体の bf16 と共有 ---------------------------------------------------------
    print("== retarget model params to share the engine's bf16 tensors")
    k0 = SHAPES[0]
    eng = build(dec, k0, NonCausalFast3)
    with torch.no_grad():
        out0 = dec.decode_rgb_uint8(zs[k0])
    assert torch.equal(out0, ref_out[k0]), "same-build mismatch?!"
    fp32_backup = {}
    for blk, lw in zip(model.blocks, eng.lw):
        for mod, (wk, bk) in ((blk.attn.to_qkv, ("wqkv", "bqkv")), (blk.attn.to_out, ("wo", "bo")), (blk.ff.w2, ("w2", "b2"))):
            mod.weight.data = lw[wk]; mod.bias.data = lw[bk]
        # w1 は interleave 済みで共有不可 → 素の bf16 コピーを持つ
        blk.ff.w1.weight.data = blk.ff.w1.weight.detach().to(BF16).contiguous()
        blk.ff.w1.bias.data = blk.ff.w1.bias.detach().to(BF16)
    torch.cuda.synchronize(DEV); torch.cuda.empty_cache()
    mem("model retargeted (+ engine k0 resident)")
    pop_all(dec)
    mem("engines dropped; model (mixed bf16/fp32) resident alone")
    small = tensor_bytes([p for n, p in model.named_parameters() if ".attn." not in n and ".ff." not in n] + list(model.buffers()))
    print(f"  model non-block (fp32) params+buffers: {gb(small)} GB; whole model {gb(tensor_bytes(list(model.parameters()) + list(model.buffers())))} GB")

    # --- 差し替え後の構築: 一致・時間・ピーク ---------------------------------------------------------------
    print("== rebuilds from the retargeted model (no transfer)")
    for rnd in range(2):
        for k in SHAPES:
            pop_all(dec)
            eng = build(dec, k, NonCausalFast3)
            shared = sum(1 for blk, lw in zip(model.blocks, eng.lw) if lw["wqkv"].data_ptr() == blk.attn.to_qkv.weight.data_ptr())
            with torch.no_grad():
                out = dec.decode_rgb_uint8(zs[k])
            diff = (out.int() - ref_out[k].int()).abs()
            print(f"  round {rnd} {k}: shared wqkv {shared}/{len(eng.lw)} layers; uint8 max|diff| {int(diff.max())}, "
                  f"mean {float(diff.float().mean()):.5f}, exact {bool(torch.equal(out, ref_out[k]))}")
    mem("end (one engine resident)")


if __name__ == "__main__":
    main()
