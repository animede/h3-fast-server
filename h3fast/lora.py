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
"""h3-fast-engine: turbo LoRA の実行時適用(融合、compile 下は新テンソル出力)。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
2026-12-08 時点の版から取り出し、固定プロファイル向けに環境変数の既定を整理する。"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


_h3_lf = os.environ.get("H3_LORA_FUSE", "2").strip()  # h3-fast-engine 既定 2
H3_LORA_FUSE = int(_h3_lf) if _h3_lf in ("1", "2") else 0


H3_LORA_COMPILE_OOP = os.environ.get("H3_LORA_COMPILE_OOP", "1").strip() == "1"


class _TurboLoRALinear(torch.nn.Module):
    """`y = base(x) + B(A(x))`, applied at run time (never fused into `base`'s weight).

    Verbatim port of the LoRA author's own `LoRALinear` (`generate.py` in
    `larryvrh/MiniMax-H3-Turbo-Lora`, fetched and read as part of this task, per the
    task brief's instruction to cross-check the reference sampler line-for-line): "Folding
    it into the (bf16) base weight instead would round most of the update away when it is
    small relative to the weight". `a`/`b` are the checkpoint's own `lora_A.weight`
    (`[rank, in_features]`) / `lora_B.weight` (`[out_features, rank]`) tensors, registered as
    buffers (not parameters -- this project only ever runs inference, no autograd needed,
    and a buffer follows `.to(device)`/`.to(dtype)` calls on the parent module the same way a
    parameter would). No extra scale factor: every rank in this checkpoint (64 for
    attn/mlp, 16 for adaln_proj) is used with alpha == rank in the author's own code, i.e.
    scale == 1 always -- reproduced by this task's own inspection of the checkpoint (no
    `alpha` key anywhere in the safetensors file, and the reference's own `LoRALinear.forward`
    has no scale multiply either).
    """

    def __init__(self, base: torch.nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.register_buffer("lora_a", lora_a, persistent=False)
        self.register_buffer("lora_b", lora_b, persistent=False)
        # LoRA デルタの適用係数。Ostris 版 (comfy) は alpha==rank で常に 1.0 (既定値の
        # まま = 従来と bit 同一の挙動)。lightx2v 版 (diffusers ネイティブ) は
        # H3_TURBO_LORA_SCALE のモジュールコメントのとおり 0.094 が実測既定。
        self.scale = float(scale)
        # Instant on/off toggle for the *instant-apply* settings group (turbo LoRA is
        # request-scoped, not reload-scoped -- see the task brief / core/settings.py):
        # the wrapper module itself is only ever installed once (lazily, on first
        # request with turbo=1), then left in place permanently and just flipped on/off
        # per request via this flag. Cheap (`if` + early return, no tensor op) and safe
        # to flip from the request thread while `_load_lock` is held, matching how every
        # other per-request knob (FBC threshold, attention backend) in this file is
        # applied: no reload, no module replacement, just a stored setting the next
        # forward call reads.
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        if H3_LORA_FUSE:
            return self._forward_fused(x)
        # scale=1.0 のとき `1.0 * delta` は IEEE 的に恒等なので、Ostris 版の従来挙動と
        # bit 単位で同一 (回帰性を保つ)。
        return self.base(x) + self.scale * torch.nn.functional.linear(
            torch.nn.functional.linear(x, self.lora_a), self.lora_b
        )

    def _forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        """H3_LORA_FUSE=1/2 の経路(モジュール先頭のコメント参照)。"""
        y = self.base(x)
        t = torch.nn.functional.linear(x, self.lora_a)
        if H3_LORA_FUSE >= 2 and y.is_contiguous() and t.dtype == y.dtype == self.lora_b.dtype:
            n = y.shape[-1]
            if H3_LORA_COMPILE_OOP and torch.compiler.is_compiling():
                # torch.compile 下では y(dynamo 対象外の CK 線形層の出力 = コンパイル済みグラフへの入力)への in-place
                # 加算が functionalize され「別に計算 → y へ書き戻し」になり、層ごと・評価ごとに出力全体のコピー
                # (triton_poi_fused_copy__view、nsys で 6.3%)が出ていた。コンパイル中は新しいテンソルへ出す(15.46)。
                return torch.addmm(y.view(-1, n), t.reshape(-1, t.shape[-1]), self.lora_b.t(),
                                   alpha=self.scale).view(y.shape)
            y.view(-1, n).addmm_(t.reshape(-1, t.shape[-1]), self.lora_b.t(), alpha=self.scale)
            return y
        d = torch.nn.functional.linear(t, self.lora_b)
        if self.scale != 1.0:
            d = self.scale * d
        return y + d

    # `MiniMaxH3AdaLayerNormModulation.forward()`/`MiniMaxH3AdaLayerNormOut.forward()`
    # (transformer_minimax_h3.py) both read `self.linear.weight.dtype` directly to decide
    # what dtype to cast their SiLU'd input to, bypassing this wrapper's own `forward()`
    # entirely -- reproduced by this task's own verification
    # (`scripts/probe_turbo_lora_apply.py`): `AttributeError: '_TurboLoRALinear' object
    # has no attribute 'weight'`, the identical pitfall diffusers-server's sibling
    # project hit with JoyAI's `PatchifyLinear` (per that project's memory notes on this
    # exact failure mode). `.weight`/`.bias` here alias straight through to `base` so any
    # code elsewhere that introspects a wrapped Linear's weight tensor directly (instead
    # of calling it) keeps working unmodified.
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features


def set_turbo_lora_enabled(transformer, enabled: bool) -> int:
    """Flip every already-wrapped `_TurboLoRALinear` module's `enabled` flag in place.

    Instant, no reload: `apply_turbo_lora()` only ever needs to run once per transformer
    (wrapping is structural -- replacing `nn.Linear` modules with `_TurboLoRALinear`
    ones); a *disabled* wrapper's `forward()` degrades to exactly `self.base(x)` (see
    `_TurboLoRALinear.forward`), so toggling this flag on/off between requests is
    numerically equivalent to the LoRA never having been applied at all, without paying
    the ~780MB download + fuse_projections()/wrap cost again. Returns the number of
    wrapper modules found (0 if the turbo LoRA was never applied to this transformer --
    callers use this to distinguish "toggled" from "nothing to toggle, apply it first").
    """
    n = 0
    for module in transformer.modules():
        if isinstance(module, _TurboLoRALinear):
            module.enabled = enabled
            n += 1
    return n


# --- 移植: LoRA チェックポイントの形式判定とスケール ---
# h3-fast-engine 既定: 4 step 用 ref2v LoRA(lightx2v、metadata の scale 0.0625)を強度 0.8 → 0.05(development-notes 15.20)
H3_TURBO_LORA_SCALE_RAW = os.environ.get("H3_TURBO_LORA_SCALE", "0.05").strip()
def detect_turbo_lora_format(lora_path: str) -> str:
    """turbo LoRA チェックポイントのキー形式を判定する: "comfy" | "diffusers"。

    - comfy (Ostris 版): `blocks.N.attn.qkv_proj.lora_A.weight` -- 融合QKVを対象と
      するため適用に `fuse_projections()` (= int8 では `aten.cat` 非互換) が要る
    - diffusers (lightx2v 版): `transformer_blocks.N.attn.to_q.lora_A.default.weight`
      -- パスがそのままモジュールパスで、融合不要 (int8 でも適用可)

    ヘッダのキーだけ読む (テンソル本体はロードしない) ので軽い。未知の形式は
    ValueError -- 黙って誤った適用関数に流さない。
    """
    from safetensors import safe_open

    with safe_open(lora_path, framework="pt") as f:
        keys = list(f.keys())
    # comfy 署名 (`qkv_proj`) を先に見ること: Ostris 版も `token_refiner.blocks.*` の
    # キーを持つため、プレフィックスだけで diffusers 判定すると誤検出する
    # (実ファイルで再現して修正済み)。
    if any(".qkv_proj.lora_A." in k for k in keys):
        return "comfy"
    if any(".attn.to_q.lora_A." in k for k in keys):
        return "diffusers"
    raise ValueError(
        f"unrecognized turbo LoRA key format in {lora_path} "
        f"(sample keys: {keys[:3]}) -- expected comfy (qkv_proj) or diffusers-native "
        "(transformer_blocks.*.to_q) layout."
    )


def resolve_turbo_lora_scale(lora_format: str, lora_path: str | None = None) -> float:
    """適用係数を解決する。優先順位:

    1. `H3_TURBO_LORA_SCALE` が明示されていればそれを最優先。
    2. 未指定なら、`lora_path` のチェックポイント自身の safetensors metadata に
       `alpha` があれば `scale = float(alpha) / rank` を使う (rank はソート済み
       最初の `lora_A` キーの shape[0] -- lightx2v/Minimax-h3-Turbo の3ファイルは
       いずれも128)。2026-08-12 に追加された v1.0 系 (8step/768p) はどちらも
       metadata に `alpha` を持つ (8step: alpha='8' -> scale=0.0625, 768p:
       alpha='128' -> scale=1.0 -- 実測でスパイク済み、README「2026-08-12」節参照)
       ので、ここで自動導出できる。
    3. metadata に `alpha` が無ければ (例: 旧 v0.1 ファイル) 形式ごとの実測既定へ
       フォールバック: comfy=1.0 / diffusers=0.094 (導出と強度スイープの実測は
       H3_TURBO_LORA_SCALE のモジュールコメントと README を参照)。

    解決した scale とその出典を1行 logger.info する。
    """
    if H3_TURBO_LORA_SCALE_RAW:
        scale = float(H3_TURBO_LORA_SCALE_RAW)
        logger.info("turbo LoRA scale resolved: %.4f (source=env H3_TURBO_LORA_SCALE)", scale)
        return scale

    if lora_path is not None:
        try:
            from safetensors import safe_open

            with safe_open(lora_path, framework="pt") as f:
                metadata = f.metadata() or {}
                # `lora_alpha` は PDMD 版 (pdmd2026/*) の metadata キー名
                alpha_raw = metadata.get("alpha") or metadata.get("lora_alpha")
                if alpha_raw is not None:
                    lora_a_keys = sorted(k for k in f.keys() if ".lora_A." in k)
                    rank = f.get_slice(lora_a_keys[0]).get_shape()[0]
                    scale = float(alpha_raw) / rank
                    logger.info(
                        "turbo LoRA scale resolved: %.4f (source=metadata alpha=%s, rank=%d, file=%s)",
                        scale, alpha_raw, rank, lora_path,
                    )
                    return scale
        except Exception:
            logger.warning(
                "turbo LoRA metadata alpha probe failed for %s, falling back to format default",
                lora_path, exc_info=True,
            )

    scale = 1.0 if lora_format == "comfy" else 0.094
    logger.info("turbo LoRA scale resolved: %.4f (source=format-default, format=%s)", scale, lora_format)
    return scale


# --- 移植: diffusers ネイティブ形式(lightx2v)の LoRA を Linear に巻く ---
def _get_module_by_dotted_path(root: torch.nn.Module, path: str) -> torch.nn.Module:
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _set_module_by_dotted_path(root: torch.nn.Module, path: str, value: torch.nn.Module) -> None:
    *parent_parts, leaf = path.split(".")
    parent = root
    for part in parent_parts:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    if leaf.isdigit():
        parent[int(leaf)] = value
    else:
        setattr(parent, leaf, value)


def apply_diffusers_turbo_lora(transformer, lora_path: str, scale: float) -> int:
    """diffusers ネイティブキーの turbo LoRA (lightx2v 版) を融合なしで巻く。

    `apply_turbo_lora()` (comfy 版) との違い: `fuse_projections()` も
    `delattr(to_q/to_k/to_v)` も**呼ばない** -- キーのドット付きパスがそのまま
    モジュールパスなのでキーマップも不要。`torch.cat` を一切呼ばないため、torchao
    int8 量子化済み transformer にもそのまま適用できる (`Int8Tensor` の base(x) は
    weight-only 量子化なので出力 dtype は入力活性化 (bf16) に従い、bf16 の LoRA
    デルタとの加算に dtype 不整合は無い -- torchao 0.17.0 の int8_tensor.py で確認)。
    2026-08-08 のスパイク (`scripts/probe_lightx2v_turbo.py`) で int8 への適用と
    4steps の品質を実測済み。

    注意: `H3_INT8_MODULES_TO_NOT_CONVERT` に `token_refiner` が入っているため、int8
    モードでは transformer_blocks 側 (300モジュール) が int8 ベース + bf16 デルタ、
    token_refiner 側 (12モジュール) が bf16 ベース + bf16 デルタの混在になる --
    スパイクで生成まで通ることを確認済み (実害は観測されていない)。

    既に comfy 版が適用済み (= `fused_projections` が真で to_q が無い) の transformer
    には適用できないので、事前に検出して明確に拒否する。返り値は巻いた Linear 数
    (このチェックポイントでは 312 = 50ブロック×6 + refiner 2ブロック×6)。
    """
    from safetensors.torch import load_file

    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

    for module in transformer.modules():
        if isinstance(module, MiniMaxH3Attention) and getattr(module, "fused_projections", False):
            raise RuntimeError(
                "transformer の QKV が既に融合されています (comfy 版 turbo LoRA を適用済み?)。"
                "diffusers ネイティブ LoRA は未融合の to_q/to_k/to_v を対象とするため適用できません。"
            )

    t_load = time.time()
    lora_sd = load_file(lora_path)
    # キー形式の正規化: lightx2v 版は `<path>.lora_A.default.weight`、PDMD 版
    # (pdmd2026/pdmd_{2,4}NFE_lora) は `transformer.<path>.lora_A.weight`。どちらも
    # `<path>.lora_A.default.weight` へ揃える (既存の lightx2v ファイルは無変更で通る)。
    _norm: dict[str, torch.Tensor] = {}
    for k, v in lora_sd.items():
        nk = k[len("transformer."):] if k.startswith("transformer.") else k
        nk = nk.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        _norm[nk] = v
    lora_sd = _norm
    paths = sorted({k.rsplit(".lora_", 1)[0] for k in lora_sd if ".lora_" in k})
    device = next(transformer.parameters()).device
    n_wrapped = 0
    for path in paths:
        lora_a = lora_sd[f"{path}.lora_A.default.weight"].to(device=device, dtype=torch.bfloat16)
        lora_b = lora_sd[f"{path}.lora_B.default.weight"].to(device=device, dtype=torch.bfloat16)
        base_linear = _get_module_by_dotted_path(transformer, path)
        if not isinstance(base_linear, torch.nn.Linear):
            raise RuntimeError(
                f"expected transformer.{path} to be an nn.Linear, got {type(base_linear).__name__}"
            )
        if lora_a.shape[1] != base_linear.in_features or lora_b.shape[0] != base_linear.out_features:
            raise RuntimeError(
                f"turbo LoRA shape mismatch for {path!r}: lora_A={tuple(lora_a.shape)} "
                f"lora_B={tuple(lora_b.shape)} vs in_features={base_linear.in_features} "
                f"out_features={base_linear.out_features}"
            )
        _set_module_by_dotted_path(transformer, path, _TurboLoRALinear(base_linear, lora_a, lora_b, scale=scale))
        n_wrapped += 1
    logger.info(
        "diffusers-native turbo LoRA applied: %d Linear layers wrapped (scale=%.3f) from %s in %.2fs",
        n_wrapped, scale, lora_path, time.time() - t_load,
    )
    return n_wrapped
