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
"""h3-fast-engine: プロンプト・参照の符号化と埋め込みキャッシュ、参照 prefix cache。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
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

import collections  # noqa: E402
import gc  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import weakref  # noqa: E402

# h3-fast-engine の固定値(32gb-blackwell プロファイル): 投影 TE は使わない、参照 prefix cache は 1 件で CPU に退避、
# 参照 latent cache あり、hyperflow なし。
H3_TE_PROJ = ""
H3_REF_PREFIX_CACHE_SINGLE = True
H3_REF_PREFIX_PARK = True
H3_REF_LATENT_CACHE = True
H3_HYPERFLOW = False
H3_DECODE_DEVICE = ""
H3_DECODE_STREAM = True
H3_TE_PROJ_UNSUPPORTED_TOKEN_ID_START = 0  # 投影 TE は使わない
_TeProjection = None
H3_REF_IMAGE_SHORT_EDGE_DEFAULT = 768


def gpu_mem_gb() -> dict:
    return {"allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2), "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


class _PhaseTimer:
    """移植元の区間計測は使わない(no-op)。"""

    def __init__(self, label: str = ""):
        self._label = label

    def mark(self, name: str) -> None:
        return None

    def report(self, total_hint=None) -> None:
        return None


def _reject_unsupported_proj_tokens(token_ids: list[int]) -> None:
    """H3_TE_PROJ 有効時、4B の語彙に無いトークン (id >= 151669、`<d>`/`</d>` 等) を
    含むプロンプトを明示的に拒否する。呼び出し側 (`_encode_h3_prompt` /
    `_encode_ref2va_prompt` / `_encode_ref_prompts_shared_prefix`) はトークン化
    (H3 トークナイザ、通常語彙は 4B とID完全一致) の直後にこれを呼ぶ。"""
    bad = sorted({t for t in token_ids if t >= H3_TE_PROJ_UNSUPPORTED_TOKEN_ID_START})
    if bad:
        # 文面は**そのまま UI のエラー表示に出る**ので、原因だけでなく「次に何をすれば
        # よいか」まで書く (2026-08-12 に改稿)。自動でのTE切替はしない方針 -- 32B TE は
        # 常駐 21GB (投影TE は 3.11GB) で速度も落ちるため、切り替えるかどうかは
        # オペレーターの判断に委ねる。UI の再ロード設定パネルなら再起動なしで切替可能。
        raise ValueError(
            "台詞タグ <d>…</d> は現在の設定では使えません。"
            "いま有効な投影TE (Qwen3-VL-4B) の語彙に H3 固有の台詞タグが無いためです"
            f"(該当トークンID: {bad})。\n"
            "台詞を喋らせるには、次のいずれかにしてください:\n"
            "(1) 【推奨】UI 右側の「再ロードが必要な設定」パネルで **投影TE を OFF** にして"
            "適用する → 32B TE に切り替わり <d> が使えます"
            "(再起動不要。ただし TE 常駐が 3.11GB → 21GB に増え、生成も遅くなります)。\n"
            "(2) 台詞を音声参照 (fully_copy) で入れる → 投影TE のままで使えます。\n"
            "(3) <d> タグを外し、地の文で「〜と挨拶する」のように書く → 発話らしい音は出ますが、"
            "台詞の内容は保証されません。"
        )


def _te_projection_for(components) -> "_TeProjection | None":
    """有効な `H3_TE_PROJ` 投影インスタンスを返す (`_load_text_encoder_proj` がロード時に
    一度だけ `components._te_projection` へセットする)。無効なら None -- 呼び出し側は
    None のとき従来経路 (32B TE, `components.text_encoder_layer`=50) をそのまま使う。"""
    return getattr(components, "_te_projection", None)


def _te_encoder_layer_for(components) -> int:
    """`get_qwen3vl_prompt_embeds` / 直接呼び出しへ渡す `text_encoder_layer`。投影が
    有効なら 4B 側の tap (既定24)、無効なら従来どおり `components.text_encoder_layer`
    (32B TE の50)。"""
    proj = _te_projection_for(components)
    return proj.tap if proj is not None else components.text_encoder_layer


@dataclass
class _SingleRefPrefixEntry:
    """`H3_REF_PREFIX_CACHE_SINGLE` の1エントリ (同時に1つだけ保持する)。

    `cache`/`prefix_hidden` は GPU 常駐 (実測 ~1.0GiB + ~40MiB)。`rope_deltas` を
    一緒に持つのが要点 -- 下の `_encode_ref2va_prompt_prefix_cached` の docstring 参照。
    """

    key: str
    cache: object            # transformers DynamicCache (プレフィックス長に crop 済み)
    prefix_hidden: torch.Tensor
    prefix_tags: list[int]
    prefix_len: int
    rope_deltas: torch.Tensor | None
    te_ref: object           # weakref.ref(text_encoder) -- 解放/再ロードの検出用
    device: torch.device
    dtype: torch.dtype
    te_layer: int
    te_proj_id: int | None
    nbytes: int
    # `H3_REF_PREFIX_PARK=1` のとき、KV (cache.layers[*].keys/values) が今 CPU にあるか。
    parked: bool = False


_single_ref_prefix_entry: "_SingleRefPrefixEntry | None" = None


def _park_prefix_entry(entry: "_SingleRefPrefixEntry") -> None:
    """KV を CPU (pinned) へ退避する (`H3_REF_PREFIX_PARK`)。値は不変、置き場所だけ変える。
    小さいテンソル (~100 個 x ~10MiB) の移動で、モジュール丸ごとのスワップではない。"""
    if entry.parked:
        return
    t0 = time.time()
    for layer in entry.cache.layers:
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if t is not None and t.is_cuda:
                setattr(layer, name, t.detach().to("cpu").pin_memory())
    entry.parked = True
    # decode を別ストリーム/別 GPU で重ねている間 (H3_DECODE_STREAM / H3_DECODE_DEVICE) は
    # empty_cache を呼ばない: 全デバイスのキャッシュを解放するため、前リクエストの decode と
    # 衝突して "illegal memory access" になる (2026-10-05 probe で再現: REF_PREFIX_PARK + DECODE_DEVICE)。
    # 解放した 0.2GiB はアロケータのキャッシュに残り、次の denoise で再利用される。
    if not (H3_DECODE_STREAM or H3_DECODE_DEVICE):
        gc.collect()
        torch.cuda.empty_cache()
    logger.info("single ref-prefix cache parked on CPU (%.2fGiB) in %.2fs. gpu=%s",
                entry.nbytes / 1024**3, time.time() - t0, gpu_mem_gb())


def _unpark_prefix_entry(entry: "_SingleRefPrefixEntry") -> None:
    """`_park_prefix_entry` の逆。継続 forward の直前に呼ぶ。"""
    if not entry.parked:
        return
    t0 = time.time()
    for layer in entry.cache.layers:
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if t is not None and not t.is_cuda:
                setattr(layer, name, t.to(entry.device, non_blocking=True))
    torch.cuda.synchronize()
    entry.parked = False
    logger.info("single ref-prefix cache unparked to %s in %.2fs", entry.device, time.time() - t0)


def _clear_single_ref_prefix_cache(reason: str) -> None:
    """単発プレフィックスキャッシュを捨てる (VRAM も返す)。

    呼ばれる場所は3つ: (1) キー不一致・条件外 (動画参照など) で作り直すとき、
    (2) `_free_text_encoder()` が実際に TE を落とすとき (KV は TE と同じ計算グラフの
    産物なので、TE が入れ替わったら必ず捨てる)、(3) `unload()`。
    """
    global _single_ref_prefix_entry
    if _single_ref_prefix_entry is None:
        return
    freed = _single_ref_prefix_entry.nbytes / 1024**3
    _single_ref_prefix_entry = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("single ref-prefix cache cleared (%.2fGiB): %s", freed, reason)


_ref_latent_cache_entry: "tuple[str, list[torch.Tensor]] | None" = None


_ref_latent_cache_stats = {"hit": 0, "miss": 0, "bypass": 0}


def _ref_latent_cache_key(pipe, image_refs: list, short_edge) -> str:
    """画像参照 (正規化後) の実ピクセルとエンコード条件から、キャッシュキーを作る。"""
    h = hashlib.md5()
    for ref in image_refs:
        arr = np.ascontiguousarray(np.array(ref.image))
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        h.update(hashlib.md5(arr.tobytes()).digest())
    vae = pipe.vae
    h.update(repr((
        int(getattr(pipe, "keyframe_encode_seed", -1)),
        tuple(pipe.pixel_mean), tuple(pipe.pixel_std),
        str(next(vae.parameters()).dtype), short_edge, len(image_refs),
    )).encode())
    return h.hexdigest()


def _single_ref_prefix_cache_key(
    prefix_ids: list[int],
    vision_inputs: dict,
) -> str | None:
    """プレフィックスの実体からキーを作る。使えない構成なら `None`。

    キーはファイル名やリクエストIDではなく **実際にプレフィックス forward へ入る値**
    (トークン列 + 画像テンソルのバイト列 + grid) から作る。これで参照の枚数・順序
    (ラベル番号が変わる)・解像度・ピクセルの中身、どれが変わっても必ず別キーになる。
    音声は `_build_presentation` がラベルしか出さないので `prefix_ids` に自然に
    含まれ、波形そのものはキーに入らない (= 音声だけ差し替えた連投でヒットする、
    これがこの機能の狙い)。

    `None` を返す条件:
      - 動画参照がある (`pixel_values_videos`)。動画はピクセルがプレフィックスに
        入るのでリクエスト間で同一とみなせない (プローブ実測 max_abs_diff=102.0)。
      - 画像参照が1枚も無い (キャッシュする価値が無く、`pixel_values` も無い)。
    """
    if vision_inputs.get("pixel_values_videos") is not None:
        return None
    pixel_values = vision_inputs.get("pixel_values")
    if pixel_values is None:
        return None
    h = hashlib.sha256()
    h.update(np.asarray(prefix_ids, dtype=np.int64).tobytes())
    grid = vision_inputs.get("image_grid_thw")
    if grid is not None:
        h.update(grid.detach().to("cpu").contiguous().numpy().tobytes())
    pv = pixel_values.detach().to("cpu").contiguous()
    h.update(str(pv.dtype).encode())
    h.update(np.asarray(pv.shape, dtype=np.int64).tobytes())
    try:
        raw = pv.numpy()
    except TypeError:
        # bf16 等 numpy に無い dtype はバイト列として見る。
        raw = pv.view(torch.uint8).numpy()
    h.update(raw.tobytes())
    return h.hexdigest()


_prompt_embeds_cache: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()




H3_PROMPT_EMBEDS_CACHE = os.environ.get("H3_PROMPT_EMBEDS_CACHE", "1").strip() == "1"


_PROMPT_EMBEDS_CACHE_MAX = 4


def _prompt_embeds_cache_key(prompt: str, normalized_references, te_obj, device, dtype) -> str | None:
    if not H3_PROMPT_EMBEDS_CACHE or te_obj is None:
        return None
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
    )

    h = hashlib.sha256()
    h.update(prompt.encode("utf-8"))
    h.update(b"|")
    n_image = 0
    for ref in normalized_references or []:
        if isinstance(ref, MiniMaxH3ImageReference):
            n_image += 1
            img = ref.image
            if isinstance(img, torch.Tensor):
                arr = img.detach().to("cpu").contiguous()
                h.update(b"T" + str(arr.dtype).encode() + np.asarray(arr.shape, dtype=np.int64).tobytes())
                h.update(arr.view(torch.uint8).numpy().tobytes() if arr.dtype == torch.bfloat16 else arr.numpy().tobytes())
            else:
                arr = np.ascontiguousarray(np.asarray(img))
                h.update(b"N" + str(arr.dtype).encode() + np.asarray(arr.shape, dtype=np.int64).tobytes())
                h.update(arr.tobytes())
        elif isinstance(ref, MiniMaxH3AudioReference):
            h.update(b"A")  # ラベルだけがプレフィックスに入る(波形は TE に無関係)
        else:
            return None  # 動画参照など: prefix cache と同様に対象外
    if n_image == 0:
        return None
    h.update(f"|{device}|{dtype}|{id(te_obj)}|{H3_TE_PROJ}".encode())
    return h.hexdigest()


def _prompt_embeds_cache_get(key: str | None):
    if key is None:
        return None
    hit = _prompt_embeds_cache.get(key)
    if hit is None:
        return None
    _prompt_embeds_cache.move_to_end(key)
    pe, tags = hit
    return pe.clone(), (tags.clone() if isinstance(tags, torch.Tensor) else copy.deepcopy(tags))


def _prompt_embeds_cache_put(key: str | None, prompt_embeds, text_token_tags) -> None:
    if key is None:
        return
    _prompt_embeds_cache[key] = (
        prompt_embeds.detach().clone(),
        text_token_tags.detach().clone() if isinstance(text_token_tags, torch.Tensor) else copy.deepcopy(text_token_tags),
    )
    _prompt_embeds_cache.move_to_end(key)
    while len(_prompt_embeds_cache) > _PROMPT_EMBEDS_CACHE_MAX:
        _prompt_embeds_cache.popitem(last=False)


def _clear_prompt_embeds_cache(reason: str) -> None:
    if _prompt_embeds_cache:
        logger.info("prompt_embeds cache cleared (%d entries): %s", len(_prompt_embeds_cache), reason)
        _prompt_embeds_cache.clear()


def _ref_needs_encode(pipe, state) -> bool:
    """参照画像の符号化(video VAE)が要るか = latent cache に無いか。音声参照は audio_vae なので数えない。"""
    refs = state.get("normalized_references")
    images = [r for r in refs if r.kind == "image"]
    if not images or any(r.kind not in ("image", "audio") for r in refs):
        return True
    entry = _ref_latent_cache_entry
    return entry is None or entry[0] != _ref_latent_cache_key(pipe, images, pipe.config.reference_image_short_edge)


def _ref2va_encode_references(pipe, state):
    """`MiniMaxH3Ref2VAReferenceEncoderStep` の呼び出しラッパー (`H3_REF_LATENT_CACHE` 対応)。

    戻り値: `(state, status)`。status は None (フラグ OFF) / "hit" / "miss" / "bypass"。
    フラグ OFF なら元のステップを呼ぶだけで従来と完全に同一。

    ON のとき:
      * hit : 画像参照のエンコードをスキップし、保存済み latent の clone を
        `condition_latents` に入れる。音声参照 (毎回違う) は元のステップを「音声参照のみ」の
        参照リストで走らせて `audio_condition_latents` を得る (画像のエンコードは走らない)。
      * miss: 元のステップをそのまま走らせ、出来た `condition_latents` を保存する。
    ステップの出力リストは「画像/動画参照 (パック順)」と「音声持ち参照 (パック順)」で
    別々なので、画像と音声だけの構成なら両者を独立に差し替えられる (順序の取り違えが無い)。
    """
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VAReferenceEncoderStep

    global _ref_latent_cache_entry
    step = MiniMaxH3Ref2VAReferenceEncoderStep()
    if not H3_REF_LATENT_CACHE:
        _, state = step(pipe, state)
        return state, None

    refs = state.get("normalized_references")
    images = [r for r in refs if r.kind == "image"]
    others = [r for r in refs if r.kind != "image"]
    if not images or any(r.kind != "audio" for r in others):
        _ref_latent_cache_stats["bypass"] += 1
        _, state = step(pipe, state)
        return state, "bypass"

    key = _ref_latent_cache_key(pipe, images, pipe.config.reference_image_short_edge)
    entry = _ref_latent_cache_entry
    if entry is not None and entry[0] == key:
        if others:
            state.set("normalized_references", others)
            try:
                _, state = step(pipe, state)
            finally:
                state.set("normalized_references", refs)
        else:
            state.set("audio_condition_latents", [])
        # clone: 後段が in-place で触っても保存分が汚れないようにする (数 MB なので安い)。
        state.set("condition_latents", [t.clone() for t in entry[1]])
        _ref_latent_cache_stats["hit"] += 1
        return state, "hit"

    _, state = step(pipe, state)
    _ref_latent_cache_entry = (key, [t.clone() for t in state.get("condition_latents")])
    _ref_latent_cache_stats["miss"] += 1
    return state, "miss"


def _encode_ref2va_prompt_prefix_cached(
    components,
    prompt: str,
    normalized_references,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    r"""単発 `/api/ref2va` 用: 参照プレフィックスの KV キャッシュを**リクエスト間で**
    使い回す (`H3_REF_PREFIX_CACHE_SINGLE=1` のときだけ呼ばれる)。使えない構成なら
    `None` を返し、呼び出し側は従来の `_encode_ref2va_prompt()` へ落ちる。

    仕組みは `_encode_ref_prompts_shared_prefix` (バッチ版) と同一で、違いは
    「プレフィックスを1回の呼び出しの中で使い切らず、モジュール変数に残す」ことだけ。
    そのぶんバッチ版には無い3つの安全装置が要る:

    1. **`model.rope_deltas` の保存/復元**。これは `Qwen3VLModel` の *インスタンス状態*
       で、プレフィックス forward が書き、継続 forward が読む
       (`compute_3d_position_ids`: `past_key_values_length > 0` の枝で
       `position_ids = arange(past_len, past_len+seq) + self.rope_deltas`)。バッチ版は
       「プレフィックス→全継続」を1呼び出しで閉じるので放置できたが、リクエストを
       またぐと間に t2va のプロンプトエンコードや `/api/prompt/enhance` が挟まって
       `rope_deltas` が上書きされうる。そこでプレフィックス時の値を clone して持ち、
       **継続の直前に必ず書き戻す**。これで間に何が挟まっても継続は同じ位置IDで走る。
    2. **text_encoder の同一性チェック**。KV は特定の TE インスタンスの重みで作った
       ものなので、TE が解放/再ロード/量子化変更されたら無効。`weakref` で保持して
       「今の `components.text_encoder` と同一オブジェクトか」を毎回見る
       (`_free_text_encoder()` 側でも能動的に捨てている -- 二重の安全側)。
    3. **キーは参照の実体から**。`_single_ref_prefix_cache_key()` 参照。

    VRAM: プレフィックス 4109 トークンの `DynamicCache` は実測 ~1.0GiB
    (64層 x kv_heads 8 x head_dim 128 x K/V 2 x bf16) + `prefix_hidden` ~40MiB。
    """
    global _single_ref_prefix_entry
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from transformers.cache_utils import DynamicCache

    step = MiniMaxH3Ref2VATextEncoderStep()
    te_proj = _te_projection_for(components)
    te_layer = _te_encoder_layer_for(components)
    num_layers = components.text_encoder.config.text_config.num_hidden_layers
    if num_layers <= te_layer:
        raise ValueError(
            f"MiniMax-H3 conditions on `hidden_states[{te_layer}]` of its Qwen3-VL "
            f"conditioner, which needs more than {te_layer} decoder layers, but "
            f"`text_encoder` has {num_layers}."
        )

    t_key = time.time()
    vision_inputs, image_token_counts, video_token_counts, video_timestamps = step._gather_vision_features(
        components.processor, normalized_references, components.fps
    )
    prefix_ids, prefix_tags = step._build_presentation(
        components.tokenizer,
        "",
        normalized_references,
        image_token_counts,
        video_token_counts,
        video_timestamps,
        text_tag=components.text_tag,
        video_tag=components.video_tag,
    )
    key = _single_ref_prefix_cache_key(prefix_ids, vision_inputs)
    if key is None:
        # 動画参照あり / 画像参照なし -- この構成では持ち越せない。持っていた分は
        # VRAM を無駄に占めるだけなので捨てて、従来経路へ落とす。
        _clear_single_ref_prefix_cache("unsupported references (video or no image)")
        return None
    if te_proj is not None:
        _reject_unsupported_proj_tokens(prefix_ids)

    model = components.text_encoder.model
    hook = getattr(components.text_encoder, "_hf_hook", None)
    if hook is not None and hasattr(hook, "pre_forward"):
        hook.pre_forward(components.text_encoder)

    entry = _single_ref_prefix_entry
    hit = (
        entry is not None
        and entry.key == key
        and entry.te_ref() is components.text_encoder
        and entry.device == device
        and entry.dtype == dtype
        and entry.te_layer == te_layer
        and entry.te_proj_id == (id(te_proj) if te_proj is not None else None)
    )
    if not hit:
        if entry is not None:
            # ローカル参照を先に落としてから捨てる -- 残したままだと refcount が
            # 下がらず、新しいプレフィックスを確保する前に VRAM が返らない。
            entry = None
            _clear_single_ref_prefix_cache("reference/text-encoder changed")
        t_prefix = time.time()
        prefix_input = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        mm_token_type_ids = torch.tensor(
            components.processor.create_mm_token_type_ids([prefix_ids]), dtype=torch.long, device=device
        )
        pixel_values = vision_inputs.get("pixel_values")
        image_grid_thw = vision_inputs.get("image_grid_thw")
        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            prefix_out = model(
                input_ids=prefix_input,
                attention_mask=torch.ones_like(prefix_input),
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=(
                    None if pixel_values is None else pixel_values.to(device, components.text_encoder.dtype)
                ),
                image_grid_thw=None if image_grid_thw is None else image_grid_thw.to(device),
                pixel_values_videos=None,
                video_grid_thw=None,
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
            )
        prefix_hidden = prefix_out.hidden_states[te_layer].to(device=device, dtype=dtype)
        if te_proj is not None:
            prefix_hidden = te_proj.project(prefix_hidden, dtype=dtype)
        prefix_len = cache.get_seq_length()
        rope_deltas = getattr(model, "rope_deltas", None)
        nbytes = sum(
            t.numel() * t.element_size()
            for layer in cache.layers
            for t in (layer.keys, layer.values)
            if t is not None
        ) + prefix_hidden.numel() * prefix_hidden.element_size()
        entry = _SingleRefPrefixEntry(
            key=key,
            cache=cache,
            prefix_hidden=prefix_hidden,
            prefix_tags=list(prefix_tags),
            prefix_len=prefix_len,
            rope_deltas=None if rope_deltas is None else rope_deltas.clone(),
            te_ref=weakref.ref(components.text_encoder),
            device=device,
            dtype=dtype,
            te_layer=te_layer,
            te_proj_id=id(te_proj) if te_proj is not None else None,
            nbytes=nbytes,
        )
        _single_ref_prefix_entry = entry
        logger.info(
            "single ref-prefix cache MISS: encoded %d prefix tokens in %.1fs (key prep %.2fs), "
            "kept %.2fGiB resident (key=%s)",
            prefix_len, time.time() - t_prefix, t_prefix - t_key, nbytes / 1024**3, key[:12],
        )
    else:
        logger.info(
            "single ref-prefix cache HIT: reusing %d prefix tokens (%.2fGiB, key prep %.2fs, key=%s)",
            entry.prefix_len, entry.nbytes / 1024**3, time.time() - t_key, key[:12],
        )

    # --- 継続 (プロンプト末尾のみ) ---
    # H3_REF_PREFIX_PARK: CPU に退避していた KV をここで GPU へ戻す (MISS 直後は元々 GPU)。
    _unpark_prefix_entry(entry)
    # rope_deltas は毎回書き戻す (MISS 直後でも安いので無条件に -- 上の docstring 1.)。
    if entry.rope_deltas is not None:
        model.rope_deltas = entry.rope_deltas.clone()
    # 直前の継続で伸びたままになっていないことを保証する (正常系では継続の直後に
    # crop 済みだが、例外で抜けた場合の保険)。
    if entry.cache.get_seq_length() != entry.prefix_len:
        entry.cache.crop(entry.prefix_len)

    suffix_ids = components.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if te_proj is not None:
        _reject_unsupported_proj_tokens(suffix_ids)
    suffix_input = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    try:
        with torch.no_grad():
            suffix_out = model(
                input_ids=suffix_input,
                attention_mask=None,
                mm_token_type_ids=None,
                pixel_values=None,
                image_grid_thw=None,
                pixel_values_videos=None,
                video_grid_thw=None,
                past_key_values=entry.cache,
                use_cache=True,
                output_hidden_states=True,
            )
        if te_proj is not None:
            # 継続断片の位置0はシーケンス先頭ではないので sink_out 置換をしない
            # (`_TeProjection.project_continuation` の docstring 参照)。
            suffix_hidden = te_proj.project_continuation(suffix_out.hidden_states[te_layer], dtype=dtype)
        else:
            suffix_hidden = suffix_out.hidden_states[te_layer].to(device=device, dtype=dtype)
    finally:
        entry.cache.crop(entry.prefix_len)

    if H3_REF_PREFIX_PARK:
        # 次のリクエストまで KV は要らない (denoise/decode の VRAM を返す)。
        _park_prefix_entry(entry)
    prompt_embeds = torch.cat([entry.prefix_hidden, suffix_hidden], dim=1)
    text_token_tags = torch.tensor(
        entry.prefix_tags + [components.text_tag] * len(suffix_ids), dtype=torch.long
    )
    return prompt_embeds, text_token_tags


def _encode_ref2va_prompt(
    components,
    prompt: str,
    normalized_references: list,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Build MiniMax-H3's `ref2va` presentation of a request and encode it -- the single
    -request (non-batch) analogue of `_encode_ref_prompts_shared_prefix`, and the
    `@torch.no_grad()`-free replacement for the retired
    `MiniMaxH3Ref2VATextEncoderStep.encode_prompt` bare staticmethod this file used to
    call directly (see `_encode_h3_prompt`'s own docstring for why bypassing the block's
    `__call__` matters here -- same reasoning, ref2va's own text encoder step).

    PR #14355 (f37ab93) removed the `encode_prompt` staticmethod entirely; its role is now
    `MiniMaxH3Ref2VATextEncoderStep.__call__` (encoders.py), built out of two of that same
    class's own instance/static methods -- `_gather_vision_features` (runs the reference
    images/videos through the processor, batched per modality) and `_build_presentation`
    (tokenizes the labelled presentation: `"<Picture i>: "` / `"<Audio j>: "` /
    `"<Video k>: "` labels plus vision blocks, then the prompt verbatim) -- followed by one
    `get_qwen3vl_prompt_embeds` call. This function creates one throwaway
    `MiniMaxH3Ref2VATextEncoderStep()` instance to reuse those two methods (matching
    `__call__`'s own sequence exactly) and calls `get_qwen3vl_prompt_embeds` itself, the
    same shape `_encode_h3_prompt` already uses for t2va/fl2va.

    Args:
        components: The pipe shell (`MiniMaxH3ModularPipeline` instance).
        prompt (`str`): The prompt to encode.
        normalized_references (`list[MiniMaxH3Reference]`):
            The references already normalized by `MiniMaxH3Ref2VASetupStep` (rates/
            resolutions resolved), in packed order.
        device (`torch.device`, *optional*): The device to run the conditioner on.
        dtype (`torch.dtype`, *optional*): The dtype of the returned embeddings.

    Returns:
        `tuple[torch.Tensor, torch.Tensor]`: the `(1, num_text_tokens, 5120)` hidden
        states and the `(num_text_tokens,)` per-row modality tags.
    """
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        MiniMaxH3Ref2VATextEncoderStep,
        get_qwen3vl_prompt_embeds,
    )

    # H3_PHASE_TIMING (2026-08-27 encode-phase profiling task): this is the
    # `H3_REF_PREFIX_CACHE_SINGLE=0` / no-prefix-cache path -- the one
    # `_encode_ref2va_prompt_prefix_cached()` falls back to, and the one this task's own
    # measurement config uses. That sibling function already logs a `t_key`/`t_prefix`
    # split (see its "single ref-prefix cache MISS" log line); this mirrors the same
    # split here so the no-cache path gets equivalent visibility. No-op tuple/dict when
    # the flag is off -- `_PhaseTimer.mark()` is the only thing touched below, and it is
    # a single early-return in that case.
    _pt = _PhaseTimer("encode_ref2va_prompt")

    step = MiniMaxH3Ref2VATextEncoderStep()
    te_proj = _te_projection_for(components)
    if te_proj is not None:
        # 投影TE + 参照経路 (ref2va) は 4B の vision tower の特徴が同じ行列で正しく
        # 写るか未検証 -- 一度だけ警告する (H3_TE_PROJ のモジュールコメント参照)。
        logger.warning(
            "H3_TE_PROJ + ref2va (reference) path is UNVERIFIED -- the projection matrix "
            "was only checked against 4B text hidden states, not vision tower features."
        )
    vision_inputs, image_token_counts, video_token_counts, video_timestamps = step._gather_vision_features(
        components.processor, normalized_references, components.fps
    )
    _pt.mark("gather_vision_features")  # processor: PIL/np image -> patchified pixel_values (CPU)
    token_ids, token_tags = step._build_presentation(
        components.tokenizer,
        prompt,
        normalized_references,
        image_token_counts,
        video_token_counts,
        video_timestamps,
        text_tag=components.text_tag,
        video_tag=components.video_tag,
    )
    _pt.mark("build_presentation")  # tokenize (CPU, expected tiny)
    if te_proj is not None:
        # H3 固有の特殊トークン (`<d>`/`</d>`) は 4B の語彙に無い -- トークナイザ自体は
        # H3 のものを使い続ける (`components.tokenizer`、通常語彙は 4B とID完全一致)。
        _reject_unsupported_proj_tokens(token_ids)
    prompt_embeds = get_qwen3vl_prompt_embeds(
        components.text_encoder,
        components.processor,
        token_ids,
        vision_inputs,
        text_encoder_layer=_te_encoder_layer_for(components),
        device=device,
        dtype=dtype,
    )
    _pt.mark("conditioner_forward")  # the 32B/4B forward itself (vision tower + text decoder, GPU)
    if te_proj is not None:
        # 常に1つの自己完結したシーケンス (KVキャッシュ継続なし) なので位置0は本当に
        # シーケンス先頭 -- sink_out 置換込みの `project()` が正しい
        # (`_encode_h3_prompt` の同箇所コメント参照)。
        prompt_embeds = te_proj.project(prompt_embeds, dtype=dtype or prompt_embeds.dtype)
    _pt.report()
    return prompt_embeds, torch.tensor(token_tags, dtype=torch.long)


def _make_set_timesteps_step():
    """ref2va 経路の set_timesteps ブロックを返す。H3_HYPERFLOW 時は HyperFlow 版。

    グローバル名の import 差し替えではなくインスタンス化ヘルパーにしたのは、
    generate_ref2va() が関数ローカルで公式 `MiniMaxH3SetTimestepsStep` を import して
    おり、モジュールグローバルの上書きが効かない(= denoise 側だけ差し替わって
    set_timesteps 側が公式のまま 2-tuple を作りエラーになる)ため。両ブロックを
    必ず対で HyperFlow 版にするための単一ソース。
    """
    if H3_HYPERFLOW:
        from hyperflow_h3 import HyperFlowSetTimestepsStep
        return HyperFlowSetTimestepsStep()
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    return MiniMaxH3SetTimestepsStep()
