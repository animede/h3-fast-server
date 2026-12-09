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
"""最小エンジンの通し試験: 常駐 → 6 秒クリップを seed 違いで 3 本(先頭・末尾固定つき)→ 時間を出す。
使い方: venv/bin/python scripts/smoke_ref2va.py <参照画像> <音声 wav> <端点画像> [出力先]"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from PIL import Image  # noqa: E402

from h3fast import config as C  # noqa: E402
from h3fast.engine import FastEngine  # noqa: E402

PROMPT = ("The person in the reference image speaks naturally to the camera, front-facing or three-quarter view. "
          "The lips, teeth, and jaw move in sync with the supplied speech audio and rest closed in silence. "
          "Preserve the exact identity and appearance of the reference. Keep the head and body nearly still. "
          "Allow only tiny natural blinking and breathing. No hand gestures, nodding, swaying, broad poses, or "
          "exaggerated facial expressions. Stable camera. Keep the exact background, lighting and clothing of the reference "
          "image. Medium shot framed exactly like the reference image: head, shoulders and chest visible, same camera "
          "distance as the reference, the camera does not zoom in or push in.")

ref, aud, end = (Path(a) for a in sys.argv[1:4])
out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("/tmp/claude-1000/h3fast-smoke")
out_dir.mkdir(parents=True, exist_ok=True)
eng = FastEngine(C.PROFILES["32gb-blackwell"])
t = time.time(); print("load:", eng.load(), f"{time.time() - t:.1f}s", flush=True)
endpoint = Image.open(end)
for seed in (9401, 9402, 1004, 9600, 9601):
    r = eng.generate_ref2va(prompt=PROMPT, image=ref, audio=aud, seconds=6.0, seed=seed, out=out_dir / f"s{seed}.mp4",
                            first_frame=endpoint, last_frame=endpoint)
    print(f"seed {seed}: total {r['total_s']} te {r['text_encode_s']} prep {r['prepare_s']} denoise {r['denoise_s']} {r['step_times_s']} "
          f"decode {r['decode_s']} mux {r['mux_s']} peak {r['peak_vram_gb']}", flush=True)
