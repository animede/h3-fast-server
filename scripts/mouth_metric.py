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
"""全身構図(352x640、端点固定)の口の動きの指標: 口の領域の暗さ m(t) と音声の RMS 包絡 a(t)(24fps)の相関(±2 コマのずれで最大)、
口の動きの大きさ(m の標準偏差)、目元のちらつき(目の領域の隣接コマ差の平均)、背景の白さ(上の両隅の平均輝度)、
人物の外側の帯の最暗コマ(side、白背景で ≈253、二重露光で 240 未満)、目元の 2 階差分(d2)。構図が寄ったクリップには使えない(口の位置が固定前提)。
使い方: venv/bin/python scripts/mouth_metric.py <mp4>...   (口・目の箱は data/d8dc28c14cb0 の立ち絵に合わせてある。環境変数で変更可)"""
import os
import subprocess
import sys

import numpy as np

W, H, FPS, SR = 352, 640, 24, 16000
MOUTH = tuple(int(v) for v in os.environ.get("MOUTH_BOX", "165,110,195,128").split(","))   # x0,y0,x1,y1
EYES = tuple(int(v) for v in os.environ.get("EYES_BOX", "145,92,210,106").split(","))


def frames(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def audio_env(mp4, n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    hop = SR // FPS
    return np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])


def box(f, b):
    x0, y0, x1, y1 = b
    return f[:, y0:y1, x0:x1]


for mp4 in sys.argv[1:]:
    f = frames(mp4)
    m = 255 - box(f, MOUTH).mean(axis=(1, 2))
    a = audio_env(mp4, len(f))
    best = max((np.corrcoef(m[max(0, k):len(m) + min(0, k)], a[max(0, -k):len(a) - max(0, k)])[0, 1], k) for k in range(-2, 3))
    flick = np.abs(np.diff(box(f, EYES), axis=0)).mean()
    bg = (box(f, (0, 0, 60, 60)).mean() + box(f, (W - 60, 0, W, 60)).mean()) / 2   # 上の両隅(白背景なら ≈250)
    g = f[4:-4]   # 端点固定のコマを除く
    side = np.concatenate([g[:, :, :70].reshape(len(g), -1), g[:, :, -70:].reshape(len(g), -1)], axis=1).mean(axis=1).min()   # 人物の外側の帯(二重露光で暗くなる)
    eye2 = np.abs(box(g, EYES)[2:] - 2 * box(g, EYES)[1:-1] + box(g, EYES)[:-2]).mean()   # 2 階差分(滑らかな動きを除いたちらつき)
    tag = mp4.split("/")[-2][:12]
    print(f"{tag} mouth-audio corr {best[0]:.2f} (lag {best[1]:+d})  mouth std {m.std():.2f}  eye flicker {flick:.2f} (d2 {eye2:.2f})  bg {bg:.0f}  side {side:.0f}")
