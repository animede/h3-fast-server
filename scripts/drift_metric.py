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
"""構図の逸脱(寄り)の指標: 各フレームと参照(端点画像)の 44x80 グレー相関。全身のままなら ≈1.0、顔アップは ≈0.3。
使い方: venv/bin/python scripts/drift_metric.py <端点画像> <mp4>..."""
import subprocess
import sys

import numpy as np
from PIL import Image


def frames(mp4, w=44, h=80):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"scale={w}:{h}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


ref = np.asarray(Image.open(sys.argv[1]).convert("L").resize((44, 80))).astype(np.float32)
for mp4 in sys.argv[2:]:
    f = frames(mp4)
    c = np.array([corr(x, ref) for x in f])
    bad = (c < 0.7).mean()
    tag = mp4.split("/")[-2][:12]
    if bad:
        print(f"{tag} frames {len(f)} corr min {c.min():.2f} mean {c.mean():.2f} bad {bad * 100:.0f}%  first-bad t={np.argmax(c < 0.7) / 24:.1f}s")
    else:
        print(f"{tag} frames {len(f)} corr min {c.min():.2f} mean {c.mean():.2f} bad 0%")
