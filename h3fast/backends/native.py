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
"""生成バックエンド(本命): 同じプロセスに常駐させた FastEngine を呼ぶ。gateway 版と同じ口(upload / generate_ref2va / download)。
upload は端点・参照・音声をローカルに置くだけ。生成はスレッドで回す(gen_lock / decode_lock で前の本のデコードと重なる)。"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from pathlib import Path

from PIL import Image

from h3fast import config as C
from h3fast.engine import FastEngine

logger = logging.getLogger(__name__)


class NativeBackend:
    def __init__(self, profile: str | None = None, data_dir: Path | None = None):
        self.profile = C.resolve_profile(profile)
        self.engine = FastEngine(self.profile)
        self.assets = (data_dir or Path(os.getenv("H3FAST_DATA_DIR", "data"))) / "_assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self._paths: dict[str, Path] = {}

    def load(self) -> dict:
        return self.engine.load()

    def known_shapes(self) -> frozenset:
        return self.engine.known_shapes() if self.engine.loaded else frozenset()

    async def prepare(self, *, width: int, height: int, seconds: float) -> dict:
        return await asyncio.to_thread(self.engine.prepare, width, height, seconds)

    async def upload(self, path: Path) -> str:
        aid = uuid.uuid4().hex
        dst = self.assets / f"{aid}{path.suffix}"
        shutil.copyfile(path, dst)
        self._paths[aid] = dst
        return aid

    async def generate_ref2va(self, *, prompt: str, width: int, height: int, seconds: float, steps: int, seed: int,
                              ref_ids: list[str], audio_id: str | None, first_frame_id: str | None, last_frame_id: str | None,
                              video_vf: str | None, vocal_lock: bool = False, crf: int | None = None,
                              ref_short_edge: int | None = None) -> dict:
        out = self.assets / f"out-{uuid.uuid4().hex}.mp4"
        first = Image.open(self._paths[first_frame_id]) if first_frame_id else None
        last = Image.open(self._paths[last_frame_id]) if last_frame_id else None
        res = await asyncio.to_thread(
            self.engine.generate_ref2va, prompt=prompt, image=[self._paths[r] for r in ref_ids], audio=self._paths[audio_id] if audio_id else None, width=width, height=height,
            seconds=seconds, seed=seed, out=out, first_frame=first, last_frame=last, steps=steps, video_vf=video_vf, crf=crf,
            vocal_lock=vocal_lock, ref_short_edge=ref_short_edge)
        return {"video_url": str(out), "timings": _timings(res)}

    async def generate_fl2va(self, *, prompt: str, width: int, height: int, seconds: float, steps: int | None, seed: int,
                             first_id: str | None, last_id: str | None, video_vf: str | None, crf: int | None = None) -> dict:
        out = self.assets / f"out-{uuid.uuid4().hex}.mp4"
        first = Image.open(self._paths[first_id]) if first_id else None
        last = Image.open(self._paths[last_id]) if last_id else None
        res = await asyncio.to_thread(self.engine.generate_fl2va, prompt=prompt, first=first, last=last, width=width, height=height,
                                      seconds=seconds, seed=seed, out=out, steps=steps, video_vf=video_vf, crf=crf)
        return {"video_url": str(out), "timings": _timings(res)}

    async def generate_t2va(self, *, prompt: str, width: int, height: int, seconds: float, steps: int | None, seed: int,
                            video_vf: str | None, crf: int | None = None) -> dict:
        out = self.assets / f"out-{uuid.uuid4().hex}.mp4"
        res = await asyncio.to_thread(self.engine.generate_t2va, prompt=prompt, width=width, height=height, seconds=seconds, seed=seed,
                                      out=out, steps=steps, video_vf=video_vf, crf=crf)
        return {"video_url": str(out), "timings": _timings(res)}

    async def download(self, url: str, target: Path) -> None:
        shutil.move(url, target)


def _timings(res: dict) -> dict:
    keys = {"denoise_s": "denoise_time_s", "decode_s": "decode_time_s", "mux_s": "mux_time_s", "total_s": "total_elapsed_s",
            "peak_vram_gb": "peak_vram_gb", "num_frames": "num_frames", "text_encode_s": "text_encode_s", "prepare_s": "prepare_s",
            "switch_s": "switch_s", "sol_rebuild_s": "sol_rebuild_s"}
    return {v: res.get(k) for k, v in keys.items()}
