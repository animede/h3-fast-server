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
"""h3-fast-server: 音声の固定(vocal_lock)と先頭・末尾コマの固定。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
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

from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3AudioReference  # noqa: E402

# 先頭・末尾固定の符号化結果(CPU テンソル、数 MB)。キーは種別・キャンバス・画素の md5。古いものから捨てる。
_PIN_LATENT_CACHE: "__import__('collections').OrderedDict" = __import__("collections").OrderedDict()


_FRAME0_TL = threading.local()


def set_request_first_frame(image, last_image=None):
    """ref2va の先頭フレーム固定(2026-12-07 実験、`first_frame` フォーム)。PIL 画像か None。
    発話チャンクの先頭コマを指定画像(待機アンカー等)に固定し、fl2va のように端点の画素を引き継がせる。
    仕組みは vocal_lock の音声行固定と同じ: 生成側の先頭潜在フレームの行を、指定画像を VAE で 1 コマ符号化した
    潜在(fl2va のキーフレームと同じく t=0.999 まで加ノイズ)で置き換え、`num_condition_video_rows` を膨らませて
    denoise 中は書き換えさせない。ref2va の transformer はこの使い方で学習していない(効くかは実測で判断)。"""
    _FRAME0_TL.image = image
    _FRAME0_TL.latents = None
    _FRAME0_TL.orig = None
    # 末尾コマ固定(`last_frame` フォーム): 末尾の潜在フレームは時間方向に 4 コマを圧縮した潜在なので、1 コマ符号化
    # (空間エンコーダのみ)では分布が違う。指定画像の静止 22 コマ(17+5)を符号化した最後の潜在を使う。末尾の行は
    # 生成行の最後にあり条件行(先頭に並ぶ前提)にできないので、行ごとの timestep を条件行と同じ水準(0.999)に書き換え、
    # スケジューラの各 step の後に値を書き戻す(_LoopSchedulerStep のフック)。
    _FRAME0_TL.last_image = last_image
    _FRAME0_TL.last_latents = None
    _FRAME0_TL.last_rows = None


def _build_frame0_pin_latents(pipe, state) -> None:
    """VAE が GPU にある窓(参照エンコード直後)で呼ぶ。指定画像をキャンバスへカバー切り出しして 1 コマ符号化。"""
    image = getattr(_FRAME0_TL, "image", None)
    last_image = getattr(_FRAME0_TL, "last_image", None)
    _FRAME0_TL.latents = None
    _FRAME0_TL.last_latents = None
    if image is None and last_image is None:
        return
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from PIL import ImageOps

    height, width = int(state.get("height")), int(state.get("width"))
    vae = pipe.vae
    dev = next(vae.parameters()).device

    def _key(img, kind):
        import hashlib

        return (kind, width, height, hashlib.md5(img.tobytes()).hexdigest(), img.size)

    def _pixels(img):
        fitted = ImageOps.fit(img.convert("RGB"), (width, height), method=Image.LANCZOS)
        return torch.from_numpy(np.asarray(fitted).copy()).permute(2, 0, 1)[None, :, None].to(dev)

    with torch.no_grad():
        if image is not None:
            key = _key(image, "first")
            if key not in _PIN_LATENT_CACHE:
                _PIN_LATENT_CACHE[key] = encode_vae_condition(vae, _pixels(image), pipe.pixel_mean, pipe.pixel_std,
                                                              pipe.keyframe_encode_seed)
            _FRAME0_TL.latents = _PIN_LATENT_CACHE[key]
            logger.info("first_frame pin: encoded %dx%d -> latents %s on %s", width, height,
                        tuple(_FRAME0_TL.latents.shape), dev)
        if last_image is not None:
            key = _key(last_image, "last22")
            hit = key in _PIN_LATENT_CACHE
            if not hit:
                _PIN_LATENT_CACHE[key] = _encode_static_last_latents(vae, _pixels(last_image), pipe.pixel_mean, pipe.pixel_std,
                                                                     pipe.keyframe_encode_seed)
            lat = _PIN_LATENT_CACHE[key]
            # H3_LAST_PIN_LATENTS: 末尾から何個の潜在を固定するか(1 = 末尾 4 コマ、2 = 末尾ブロック 5 コマ)。
            # 1 個だと VAE のブロック途中で生成部分とぶつかり、末尾 3〜5 コマに格子状の乱れと急変が出た(15.30)。
            keep = max(1, int(os.environ.get("H3_LAST_PIN_LATENTS", "2")))
            _FRAME0_TL.last_latents = lat[:, :, -keep:].contiguous()
            logger.info("last_frame pin: static latents %s (%s, %s), using the last %d", tuple(lat.shape),
                        "cache hit" if hit else "encoded", LAST_PIN_ENCODE, keep)
    while len(_PIN_LATENT_CACHE) > 8:
        _PIN_LATENT_CACHE.popitem(last=False)


# 末尾固定の静止潜在の作り方。clip = 静止 5 コマをチャンクに詰めずに符号化(0.6s、+3GB @640×480)。exact = 5 コマを 17 コマのチャンクに
# 詰めて符号化(1.4s、+10GB。従来の「静止 22 コマの末尾 2 潜在」とビット一致)。
LAST_PIN_ENCODE = os.environ.get("H3_LAST_PIN_ENCODE", "clip").strip() or "clip"
_LAST_PIN_TEMP_GB = {"clip": 3.1, "exact": 10.3}   # 640×480 での一時メモリの実測。画素数に比例
LAST_PIN_PARK_GB = float(os.environ.get("H3_LAST_PIN_PARK_GB", "6"))   # 一時メモリの見積りがこれを超えるときだけ transformer_ref を退避


def _encode_static_last_latents(vae, pixels1: torch.Tensor, pixel_mean, pixel_std, encode_seed: int) -> torch.Tensor:
    """静止画の末尾固定用の潜在 2 つ(時間方向に 4 コマを圧縮した潜在の分布に合わせる)。

    従来は静止 22 コマ(17+5)を符号化して末尾 2 潜在を取っていた(640×480 で 2.9s、一時 +10GB → transformer_ref の退避 0.4s も要った)。
    VAE の符号化は 17 コマのチャンクごとに独立(`_encode` は 17 の倍数に末尾コマの繰り返しで詰め、チャンクごとに `_encode_clip`)なので、
    静止 22 コマの末尾 2 潜在 = 静止 5 コマを 17 に詰めた先頭 2 潜在(ビット一致、`scripts/probe_last_pin.py`)。
    - exact: その 5 コマ(→17)の符号化。1.4s、+10GB。
    - clip(既定): 5 コマをチャンクに詰めずに `_encode_clip` へ。0.6s、+3GB。チャンク内の正規化の統計が 17 コマ分と少し違い、潜在の差は
      最大 1%・平均 0.02%(|z| 比)。posterior のサンプルノイズ(平均 2.5%)より 2 桁小さい。
    posterior のノイズは従来と同じ乱数位置(7 潜在の形で引いた末尾 2)を使うので、exact は従来の値とビット一致する。
    戻り値は encode_vae_condition と同じ正規化済み float32 CPU テンソル (1, C, 2, h, w)。"""
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    mean = torch.tensor(pixel_mean, device=pixels1.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(pixel_std, device=pixels1.device).view(1, -1, 1, 1, 1)
    x = (pixels1.to(torch.float32).div(255.0) - mean) / std
    x = x.repeat(1, 1, 5, 1, 1)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=x.is_cuda):
        if LAST_PIN_ENCODE == "exact":
            moments = vae._encode(x)                   # 17 に詰めて符号化、token_drop で 2 潜在
        else:
            moments = vae._encode_clip(x)              # 詰めずに符号化 → 2 潜在
    # 乱数は従来(7 潜在の形)と同じ位置・同じ dtype(autocast 下の fp16)で引く: 先頭 5 潜在分はダミー(値は使わない)
    moments7 = torch.cat([moments[:, :, :1].expand(-1, -1, 5, -1, -1), moments], dim=2)
    z7 = DiagonalGaussianDistribution(moments7).sample(generator=torch.Generator().manual_seed(encode_seed))
    latents = z7[:, :, -2:].to(torch.float16).float().cpu()
    return (latents - latents_mean) / latents_std


def _last_pin_temp_gb(width: int, height: int) -> float:
    return _LAST_PIN_TEMP_GB.get(LAST_PIN_ENCODE, 10.3) * (width * height) / (640 * 480)


def _pins_need_encode(state) -> bool:
    """先頭・末尾固定のどちらかが符号化(video VAE)を要するか(キャッシュに無いか)。"""
    import hashlib

    w, h = int(state.get("width")), int(state.get("height"))
    for attr, kind in (("image", "first"), ("last_image", "last22")):
        img = getattr(_FRAME0_TL, attr, None)
        if img is not None and (kind, w, h, hashlib.md5(img.tobytes()).hexdigest(), img.size) not in _PIN_LATENT_CACHE:
            return True
    return False


def _last_pin_needs_encode(state) -> bool:
    """末尾固定の静止潜在の符号化がキャッシュに無く、かつその一時メモリの見積り(clip: 640×480 で 3.1GB、画素数に比例)が
    H3_LAST_PIN_PARK_GB(既定 6)を超えるか。True のとき engine は符号化の間 transformer_ref を退避する(0.4s)。"""
    import hashlib

    img = getattr(_FRAME0_TL, "last_image", None)
    if img is None:
        return False
    w, h = int(state.get("width")), int(state.get("height"))
    key = ("last22", w, h, hashlib.md5(img.tobytes()).hexdigest(), img.size)
    return key not in _PIN_LATENT_CACHE and _last_pin_temp_gb(w, h) > LAST_PIN_PARK_GB


def _apply_frame0_pin(pipe, state) -> None:
    """latents ステップの後・timesteps ステップの前(vocal_lock の膨張と同じ位置)で呼ぶ。"""
    _FRAME0_TL.orig = None
    lat = getattr(_FRAME0_TL, "latents", None)
    if lat is None:
        return
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    latents = state.get("latents")
    ncond = int(state.get("num_condition_video_rows"))
    dev = latents.device
    noise = torch.randn(lat.shape, generator=torch.Generator().manual_seed(20261207)).to(dev)
    noised = pipe.scheduler.scale_noise(lat.to(dev), pipe.keyframe_noise_aug, noise)
    rows = patchify_video_latents(noised, pipe.patch_size).to(latents.dtype)
    per_frame = (int(state.get("latent_height")) // pipe.patch_size[1]) * (int(state.get("latent_width")) // pipe.patch_size[2])
    if rows.shape[0] != per_frame or rows.shape[1] != latents.shape[1]:
        logger.warning("first_frame pin: row shape %s does not match one latent frame (%d rows x %d) -- skipped",
                       tuple(rows.shape), per_frame, latents.shape[1])
        return
    latents[ncond:ncond + per_frame] = rows
    state.set("num_condition_video_rows", ncond + per_frame)
    _FRAME0_TL.orig = ncond
    logger.info("first_frame pin: num_condition_video_rows %d -> %d", ncond, ncond + per_frame)


def _apply_last_pin(pipe, state) -> None:
    """timesteps ステップの後で呼ぶ。末尾の潜在フレームの行を指定画像の潜在(t=0.999 まで加ノイズ)に置き換え、
    行ごとの timestep 計画でもその行を条件行と同じ max(t, 0.999) にする。"""
    _FRAME0_TL.last_rows = None
    lat = getattr(_FRAME0_TL, "last_latents", None)
    if lat is None:
        return
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    latents = state.get("latents")
    dev = latents.device
    noise = torch.randn(lat.shape, generator=torch.Generator().manual_seed(20261208)).to(dev)
    rows = patchify_video_latents(pipe.scheduler.scale_noise(lat.to(dev), pipe.keyframe_noise_aug, noise),
                                  pipe.patch_size).to(latents.dtype)
    n = rows.shape[0]
    per_frame = (int(state.get("latent_height")) // pipe.patch_size[1]) * (int(state.get("latent_width")) // pipe.patch_size[2])
    if n % per_frame or rows.shape[1] != latents.shape[1]:
        logger.warning("last_frame pin: row shape %s does not match one latent frame -- skipped", tuple(rows.shape))
        return
    latents[-n:] = rows
    video_indices = state.get("video_indices")
    tail = video_indices[-n:]
    plan = list(state.get("row_timestep_plan"))
    kna = float(pipe.keyframe_noise_aug)
    for i, (t, (uniq, inv)) in enumerate(zip(state.get("timesteps"), plan)):
        row_t = uniq[inv].clone()
        row_t[tail.to(row_t.device)] = max(float(t), kna)
        u, iv = torch.unique(row_t, sorted=True, return_inverse=True)
        plan[i] = (u.to(uniq.device), iv.to(inv.device))
    state.set("row_timestep_plan", plan)
    _FRAME0_TL.last_rows = rows
    logger.info("last_frame pin: last %d video rows pinned", n)


def _static_frame_rows(pipe, state, lowpass: int = 0) -> torch.Tensor | None:
    """端点画像の静止潜在(末尾固定の静止 22 コマの最後の潜在フレーム)を 1 フレーム分の行で返す。末尾固定が無ければ None。
    lowpass > 1 なら潜在を空間方向に 1/lowpass へ平均して戻し(双線形)、構図だけを残す。"""
    import hashlib

    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    img = getattr(_FRAME0_TL, "last_image", None)
    if img is None:
        return None
    w, h = int(state.get("width")), int(state.get("height"))
    lat = _PIN_LATENT_CACHE.get(("last22", w, h, hashlib.md5(img.tobytes()).hexdigest(), img.size))
    if lat is None:
        return None
    z = lat[:, :, -1:]
    if lowpass > 1:
        f = torch.nn.functional
        z2 = z[:, :, 0].float()
        z = f.interpolate(f.avg_pool2d(z2, lowpass, ceil_mode=True), size=z2.shape[-2:], mode="bilinear",
                          align_corners=False).unsqueeze(2).to(lat.dtype)
    return patchify_video_latents(z, pipe.patch_size)


def _first_step_drift(pipe, state, before: torch.Tensor, after: torch.Tensor) -> list[float] | None:
    """1 回目の評価の前後の生成行から x0 の推定を逆算し(x_next = r·x_t + (1−r)·x0、r = σ1/σ0)、潜在フレームごとに
    端点の静止潜在との cos 類似度を返す。構図が寄ると下がる(寄りは 1 回目で決まる)。"""
    z = _static_frame_rows(pipe, state)
    if z is None:
        return None
    s = pipe.scheduler.sigmas
    r = float(s[1] / s[0])
    x0 = (after.float() - r * before.float()) / (1.0 - r)
    per_frame = z.shape[0]
    n = x0.shape[0] // per_frame
    x0 = x0[: n * per_frame].reshape(n, -1)
    zf = z.to(x0.device).float().reshape(1, -1)
    return torch.nn.functional.cosine_similarity(x0, zf, dim=1).tolist()


def _apply_signal_leak(pipe, state, leak: float, lowpass: int = 0) -> bool:
    """構図の誘導(2026-12-08): σ 格子は従来のまま(1 回目は t=0 = 純ノイズとして評価)、生成側の映像行の初期ノイズに
    端点の静止潜在 z を leak だけ混ぜる(x = leak·z + (1−leak)·ε)。z をそのまま混ぜると参照の目の細部が生成された目と
    コマごとに重なってちらつく(5% で 2 階差分 2 倍強)ので、lowpass で構図だけにして混ぜる。末尾固定(_apply_last_pin)の前に呼ぶ。"""
    z = _static_frame_rows(pipe, state, lowpass)
    if z is None or leak <= 0:
        return False
    latents = state.get("latents")
    ncond = int(state.get("num_condition_video_rows"))
    n_gen = latents.shape[0] - ncond
    per_frame = z.shape[0]
    if n_gen % per_frame:
        logger.warning("signal leak: generated rows %d not a multiple of %d -- skipped", n_gen, per_frame)
        return False
    rows = z.to(latents.device, latents.dtype).repeat(n_gen // per_frame, 1)
    latents[ncond:] = pipe.scheduler.scale_noise(rows, float(leak), latents[ncond:])
    logger.info("signal leak: %d frames start at %.3f·z + %.3f·noise (lowpass %d)", n_gen // per_frame, leak, 1 - leak, lowpass)
    return True


def _apply_static_prior(pipe, state, sigmas: list[float]) -> bool:
    """構図の固定(2026-12-08): 生成側の映像行を純ノイズからではなく、端点画像の静止潜在 z を混ぜた x = t0·z + (1−t0)·ε から
    始める(t0 = 1 − sigmas[0])。sigma 格子も与えたものに差し替える(例 [0.9, 0.8, 0] → 評価 2 回)。
    ref2va は seed によって全身の参照でも顔アップに寄る(6.86s で 8 seed 中 4)が、プロンプトは蒸留経路(CFG なし)では効かない。
    末尾固定の静止 22 コマ潜在(_PIN_LATENT_CACHE)を全フレームに敷くので、last_frame の指定が前提。timesteps ステップの後、
    末尾固定(_apply_last_pin)の前に呼ぶ。"""
    import hashlib

    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep, patchify_video_latents

    img = getattr(_FRAME0_TL, "last_image", None)
    if img is None or not sigmas:
        return False
    w, h = int(state.get("width")), int(state.get("height"))
    lat = _PIN_LATENT_CACHE.get(("last22", w, h, hashlib.md5(img.tobytes()).hexdigest(), img.size))
    if lat is None:
        return False
    latents = state.get("latents")
    ncond = int(state.get("num_condition_video_rows"))
    per_frame = (int(state.get("latent_height")) // pipe.patch_size[1]) * (int(state.get("latent_width")) // pipe.patch_size[2])
    # latents は映像行だけ(条件行が先頭 ncond 行)。video_indices はパック済み系列での位置なので latents の添字には使えない
    n_gen = latents.shape[0] - ncond
    n_frames = n_gen // per_frame
    if n_frames * per_frame != n_gen:
        logger.warning("static prior: generated rows %d not a multiple of %d -- skipped", n_gen, per_frame)
        return False
    z = lat[:, :, -1:].to(latents.device).repeat(1, 1, n_frames, 1, 1)   # 静止クリップの定常潜在を全フレームに
    rows = patchify_video_latents(z, pipe.patch_size).to(latents.dtype)
    t0 = 1.0 - float(sigmas[0])
    latents[ncond:] = pipe.scheduler.scale_noise(rows, t0, latents[ncond:])
    # sigma 格子の差し替えと行ごとの timestep 計画の作り直し
    pipe.scheduler.set_timesteps(sigmas=list(sigmas), device=latents.device)
    state.set("timesteps", pipe.scheduler.timesteps)
    kna = float(pipe.keyframe_noise_aug)
    plan = [tuple(t.to(latents.device) for t in MiniMaxH3SetTimestepsStep.build_row_timesteps(
                state.get("video_indices"), state.get("audio_indices"), ncond, int(state.get("num_condition_audio_rows")),
                state.get("text_indices").numel(), float(ts), float(ats), max(float(ts), kna), 1.0))
            for ts, ats in zip(state.get("timesteps"), state.get("audio_timesteps"))]
    state.set("row_timestep_plan", plan)
    logger.info("static prior: %d frames x %d rows start at t0=%.3f, sigmas %s", n_frames, per_frame, t0, list(sigmas))
    return True


def _install_last_pin_hook():
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep

    if getattr(MiniMaxH3LoopSchedulerStep, "_last_pin_hooked", False):
        return
    orig = MiniMaxH3LoopSchedulerStep.__call__

    def __call__(self, components, block_state, i, t):
        components, block_state = orig(self, components, block_state, i, t)
        rows = getattr(_FRAME0_TL, "last_rows", None)
        if rows is not None:
            block_state.latents[-rows.shape[0]:] = rows
        return components, block_state

    MiniMaxH3LoopSchedulerStep.__call__ = __call__
    MiniMaxH3LoopSchedulerStep._last_pin_hooked = True


def _restore_frame0_pin(state) -> None:
    orig = getattr(_FRAME0_TL, "orig", None)
    if orig is not None:
        state.set("num_condition_video_rows", orig)
        _FRAME0_TL.orig = None
    _FRAME0_TL.last_rows = None


def _build_vocal_lock_latents(pipe, references: list, actual_num_frames: int) -> torch.Tensor | None:
    r"""Vocal Lock (`H3_VOCAL_LOCK=1`) 用: 駆動音声を encode して `(2, audio_latent_channels,
    N)` の audio_latents テンソルにして返す。`references` に `MiniMaxH3AudioReference` が
    1つも無ければ `None` を返す (呼び出し側はこれを「発動しない」合図として扱うこと)。

    最初に見つかった `MiniMaxH3AudioReference` の波形を流用する (専用の API 引数は
    追加しない -- 参照としての音声はそのまま `references` に残り、ref2va の通常の
    参照エンコード経路 (`MiniMaxH3Ref2VAReferenceEncoderStep`) が別途エンコードする)。

    正規化・エンコード手順は `MiniMaxH3Ref2VAReferenceEncoderStep.__call__`
    (diffusers `modular_pipelines/minimax_h3/encoders.py:740-760` 付近) と完全に同一
    にする (独自の正規化を発明しない): `audio_vae.encode(...)` -> `posterior.mode()`
    -> `transpose` -> `(x - latents_mean) / latents_std`。ここでは行化
    (`.reshape(-1, C)`) はせず、`MiniMaxH3PrepareLatentsStep` がそのまま受け付ける
    `(2, C, N)` 形状で返す (行化はそのステップ自身が
    `.permute(0, 2, 1).reshape(-1, C)` で行う -- 参照エンコーダ出力とビット一致する
    ことは `probe_layout.py`/`check_layout.py`/`pack_roundtrip.py` で検証済み)。

    `N = audio_latent_num_frames(actual_num_frames)` に厳密に合わせる: 波形を
    `N * 800` サンプル (audio_vae は 32000Hz・800 samples/latent) へ trim/pad してから
    encode し、encode 結果が N と1行ずれる場合に備えて encode 後にも latent 側で
    trim/pad し、`assert` で N 一致を確認する。
    """
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
        audio_latent_num_frames,
    )

    audio_ref = next((entry for entry in references if isinstance(entry, MiniMaxH3AudioReference)), None)
    if audio_ref is None:
        logger.warning(
            "H3_VOCAL_LOCK=1 ですが references に MiniMaxH3AudioReference がありません -- "
            "Vocal Lock は発動せず、通常の ref2va 経路にフォールバックします。"
        )
        return None

    device = pipe._execution_device
    audio_channels = pipe.audio_channels
    audio_latent_channels = pipe.audio_latent_channels
    target_sample_rate = pipe.audio_sampling_rate
    N = audio_latent_num_frames(actual_num_frames)
    samples_per_latent = target_sample_rate // MINIMAX_H3_AUDIO_LATENTS_PER_SECOND
    target_num_samples = N * samples_per_latent

    sample_rate = audio_ref.sample_rate
    if sample_rate is None:
        sample_rate = target_sample_rate
    orig_num_samples = int(audio_ref.audio.shape[-1])

    # `_normalize_audio_condition` は truncate のみ (max_duration 経由) で pad はしない。
    # そのため先に truncate+resample+mono->stereo をこのステップに任せ、その後 pad/trim を
    # このヘルパー側で厳密に行う (target_sample_rate に揃った後のサンプル数基準で行う
    # 必要があるため -- max_duration は resample 前の sample_rate 基準の秒数)。
    waveform = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
        audio_ref.audio,
        sample_rate,
        target_sample_rate,
        max_duration=max(orig_num_samples / sample_rate, target_num_samples / target_sample_rate),
    )
    resampled_num_samples = int(waveform.shape[-1])
    if resampled_num_samples < target_num_samples:
        waveform = torch.nn.functional.pad(waveform, (0, target_num_samples - resampled_num_samples))
    elif resampled_num_samples > target_num_samples:
        waveform = waveform[:, :target_num_samples]
    trimmed_num_samples = int(waveform.shape[-1])

    logger.info(
        "Vocal Lock: driving audio orig_samples=%d (sr=%s) -> trimmed/padded=%d samples "
        "(target N=%d, samples/latent=%d)",
        orig_num_samples, sample_rate, trimmed_num_samples, N, samples_per_latent,
    )

    audio_latents_mean = torch.tensor(pipe.audio_vae.config.latents_mean).view(1, 1, -1)
    audio_latents_std = torch.tensor(pipe.audio_vae.config.latents_std).view(1, 1, -1)

    with torch.no_grad():
        posterior = pipe.audio_vae.encode(waveform.to(device)[:, None], return_dict=False)[0]
        latents = posterior.mode().float().cpu().transpose(1, 2)  # (2, T, C)
        normalized = (latents - audio_latents_mean) / audio_latents_std  # (2, T, C)

    encoded_num_frames = normalized.shape[1]
    if encoded_num_frames != N:
        # audio_vae のチャンク境界の丸めで N と1行ずれることがある -- latent 側でも
        # 厳密に N へ trim/pad する (task の指示どおり)。
        if encoded_num_frames < N:
            pad = N - encoded_num_frames
            normalized = torch.nn.functional.pad(normalized, (0, 0, 0, pad))
        else:
            normalized = normalized[:, :N, :]

    audio_latents = normalized.transpose(1, 2).contiguous()  # (2, C, N) -- what PrepareLatentsStep expects
    assert audio_latents.shape == (audio_channels, audio_latent_channels, N), (
        f"Vocal Lock: injected audio_latents shape {tuple(audio_latents.shape)} != "
        f"expected {(audio_channels, audio_latent_channels, N)}"
    )
    logger.info(
        "Vocal Lock: encoded latent shape=%s (posterior.mode) -> injected shape=%s",
        tuple(latents.shape), tuple(audio_latents.shape),
    )
    return audio_latents


def _inflate_vocal_lock_condition_rows(state, num_generated_audio_latents: int, audio_channels: int) -> int:
    r"""Vocal Lock (`H3_VOCAL_LOCK=1`) 用: `state["num_condition_audio_rows"]` を
    「生成音声行も含めてすべて条件行」に見せかけ、denoise 中はクリーン (t=1.0固定・
    無変更) に凍結する。書き換え前の (参照行数のみの) 元の値を返す -- 呼び出し側は
    これを保持しておき、`_restore_vocal_lock_condition_rows()` に渡して必ず復元する
    こと。

    **重要**: `MiniMaxH3Ref2VADenoiseStep.__call__`
    (`MiniMaxH3DenoiseLoopWrapper.__call__`, diffusers `denoise.py:260-266`) は
    `state` から `block_state` を**ループの前に1回だけ** `get_block_state()` で
    読み出し、以後 denoise ループの全ステップはその `block_state` (ローカルな
    スナップショット) を使い回す (`state` への書き戻しはループ終了後の
    `set_block_state()` のみ)。そのため、この関数で膨らませた
    `num_condition_audio_rows` は **`denoise_step(pipe, state)` の呼び出しが
    終わるまで `state` 上で膨らんだままにしておく必要がある** (`timesteps_step` の
    呼び出しが終わった直後に戻してしまうと、後で呼ばれる denoise ループが
    元の値でスナップショットを取ってしまい、生成音声行が凍結されない)。

    呼び出し側 (`generate_ref2va()` の4分岐、将来的には `generate_ref_batch()` も) は
    「`ref2va_latents_step` の後・`timesteps_step` の前」でこれを呼び (`ref2va_latents_step`
    自身が参照行数との一致を検証するため、それより前に書き換えてはいけない)、
    「`MiniMaxH3AfterDenoiseStep` の直前」(denoise ループの後) で
    `_restore_vocal_lock_condition_rows()` を呼んで元へ戻すこと。
    """
    original = state.get("num_condition_audio_rows")
    inflated = original + num_generated_audio_latents * audio_channels
    state.set("num_condition_audio_rows", inflated)
    logger.info(
        "Vocal Lock: num_condition_audio_rows %s -> %s (freezing generated audio rows)",
        original, inflated,
    )
    return original


def _restore_vocal_lock_condition_rows(state, original: int) -> None:
    r"""`_inflate_vocal_lock_condition_rows()` が返した元の値へ `state`
    (`num_condition_audio_rows`) を戻す。`MiniMaxH3AfterDenoiseStep` の呼び出し直前に
    必ず呼ぶこと -- 戻し忘れると、生成行だけを切り出す `decoders.py` の
    `audio_rows.reshape(components.audio_channels, block_state.num_audio_latents, ...)`
    が 0 要素の reshape になり確実に落ちる。
    """
    state.set("num_condition_audio_rows", original)
    logger.info("Vocal Lock: num_condition_audio_rows restored -> %s", original)
