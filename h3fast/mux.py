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
"""h3-fast-server: 書き出し(uint8 化と ffmpeg への流し込み)。移植元 diffusers-movie-server backends/minimax-h3/core/runner.py(Apache-2.0、同一著者)。
2026-12-08 時点の版から取り出し、固定プロファイル向けに環境変数の既定を整理する。"""
from __future__ import annotations

import logging
import os
import threading
import time

from pathlib import Path

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

_FRAMES_TO_UINT8_CHUNK = 16  # フレームを小分けにして CPU へ(移植元の既定)


def frames_to_uint8(video_tensor: torch.Tensor, chunk: int = _FRAMES_TO_UINT8_CHUNK) -> np.ndarray:
    """`(F, C, H, W)` の fp32 デコード結果を `(F, H, W, C)` の uint8 numpy 配列にする。

    **なぜチャンクに分けるのか**: 素直に書くと
    `(v.permute(...).float().clamp(0,1) * 255).round().to(torch.uint8).cpu().numpy()` になるが、
    これは**全長ぶんの中間テンソルを何本も GPU 上に作る** (`float()` / `clamp` / `*255` /
    `round()` が各々新しいテンソルを返し、最後に uint8 版も作られる)。768x1344・107フレームで
    **+2.65GB** を積んでいた (2026-08-10 実測)。デコード位相のピーク 16.29GB のうち 15% が
    ここだった、という内訳の分解から見つけたもの。

    フレームを少しずつ変換して CPU 側の出力配列へ直接書き込めば、GPU に同時に存在するのは
    `chunk` フレームぶんだけになる。**実測 +2.65GB → +0.03GB (-99%)、出力は
    `np.array_equal` でバイト完全一致**。演算順序は現行と同一 (permute → float → clamp →
    ×255 → round → uint8) なので丸めも変わらない。

    `chunk` を大きくしても速度はほぼ変わらず (転送はどのみち全長ぶん)、小さくしすぎると
    Python ループのオーバーヘッドが出る。8 で削減はほぼ飽和する。
    """
    if video_tensor.dim() == 5:
        video_tensor = video_tensor[0]
    # チャネル数は実テンソルから取る (H3 は常に RGB=3 だが、置き換え前のコードは
    # チャネル数に依存しない書き方だったので、その一般性を保つ)。
    num_frames, channels, height, width = video_tensor.shape
    out = np.empty((num_frames, height, width, channels), dtype=np.uint8)
    for i in range(0, num_frames, chunk):
        part = (
            video_tensor[i : i + chunk]
            .permute(0, 2, 3, 1)
            .float()
            .clamp_(0, 1)
            .mul_(255)
            .round_()
            .to(torch.uint8)
        )
        out[i : i + chunk] = part.cpu().numpy()
        del part
    return out


def _mux_mp4_ffmpeg(frames_uint8: np.ndarray, audio_np: np.ndarray, sampling_rate: int, fps: int, mp4_path: Path,
                    mute: bool, vf: str | None, crf: int | None = None) -> None:
    import subprocess
    import tempfile
    import wave

    height, width = frames_uint8.shape[1], frames_uint8.shape[2]
    crf = str(crf) if crf is not None else (os.environ.get("H3_VIDEO_CRF", "").strip() or "23")
    preset = os.environ.get("H3_VIDEO_X264_PRESET", "medium").strip() or "medium"
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", str(fps), "-i", "-"]
    wav_path = None
    try:
        if not mute:
            fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            audio_i16 = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)  # (2, N)
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(audio_i16.shape[0])
                w.setsampwidth(2)
                w.setframerate(sampling_rate)
                w.writeframes(audio_i16.T.tobytes())
            cmd += ["-i", wav_path, "-map", "0:v", "-map", "1:a", "-c:a", "aac"]
        cmd += ["-vf", f"{vf},format=yuv420p" if vf else "format=yuv420p", "-c:v", "libx264", "-crf", crf, "-preset", preset,
                "-movflags", "+faststart", str(mp4_path)]
        proc = subprocess.run(cmd, input=np.ascontiguousarray(frames_uint8).tobytes(), capture_output=True)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg mux failed: {proc.stderr.decode()[-400:]}")
    finally:
        if wav_path:
            os.unlink(wav_path)
