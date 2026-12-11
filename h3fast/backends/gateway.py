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
"""生成バックエンド(暫定): diffusers-movie-server の gateway(:8630)を呼ぶ。専用エンジン(engine.py)ができたら差し替える。
使う口は ref2v の生成に first_frame_index / last_frame_index / video_vf の extra(2026-12-07 に gateway へ追加したもの)。"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import httpx


class GatewayBackend:
    def __init__(self, base_url: str | None = None, preset: str | None = None, poll: float = 0.1):
        self.base_url = (base_url or os.getenv("H3FAST_GATEWAY_URL", "http://127.0.0.1:8630")).rstrip("/")
        self.preset = preset or os.getenv("H3FAST_GATEWAY_PRESET", "realtime-ref2va-lx4-32gb")
        self.poll = poll

    def known_shapes(self) -> frozenset:
        return frozenset()   # 形の予算は movie-server 側が持つ

    async def upload(self, path: Path) -> str:
        async with httpx.AsyncClient(timeout=180) as c:
            with path.open("rb") as f:
                r = await c.post(f"{self.base_url}/api/v1/assets", files={"file": (path.name, f)})
        r.raise_for_status()
        return str(r.json()["id"])

    async def generate_ref2va(self, *, prompt: str, width: int, height: int, seconds: float, steps: int, seed: int,
                              ref_ids: list[str], audio_id: str | None, first_frame_id: str | None, last_frame_id: str | None,
                              video_vf: str | None, vocal_lock: bool = False, crf: int | None = None,   # crf は gateway では未対応
                              ref_short_edge: int | None = None) -> dict:
        body = {"backend": "h3", "mode": "ref2v",
                "params": {"prompt": prompt, "width": width, "height": height, "seconds": seconds, "steps": steps, "seed": seed},
                "extra": {"reference_image_short_edge": ref_short_edge or 768, "vocal_lock": vocal_lock},
                "asset_ids": [*ref_ids, *([audio_id] if audio_id else [])], "auto_load": True, "preset": self.preset}
        for key, aid in (("first_frame_index", first_frame_id), ("last_frame_index", last_frame_id)):
            if aid is None:
                continue
            if aid not in body["asset_ids"][len(ref_ids) + (1 if audio_id else 0):]:
                body["asset_ids"].append(aid)
            body["extra"][key] = body["asset_ids"].index(aid, 2)
        if video_vf:
            body["extra"]["video_vf"] = video_vf
        return await self._submit(body)

    async def _submit(self, body: dict) -> dict:
        async with httpx.AsyncClient(timeout=180) as c:
            deadline = asyncio.get_event_loop().time() + 120
            while True:
                r = await c.post(f"{self.base_url}/api/v1/generate", json=body)
                if r.status_code == 409 and asyncio.get_event_loop().time() < deadline:  # 別の生成が進行中
                    await asyncio.sleep(0.3)
                    continue
                r.raise_for_status()
                job_id = r.json()["id"]
                break
            while True:
                await asyncio.sleep(self.poll)
                st = (await c.get(f"{self.base_url}/api/v1/jobs/{job_id}")).json()
                if st.get("status") == "completed":
                    res = st.get("result") or {}
                    keys = ("denoise_time_s", "decode_time_s", "mux_time_s", "total_elapsed_s", "peak_vram_gb", "num_frames")
                    return {"video_url": res["video_url"], "timings": {k: res.get(k) for k in keys if k in res}}
                if st.get("status") in ("failed", "cancelled", "interrupted"):
                    raise RuntimeError(st.get("error") or st.get("status"))

    async def generate_fl2va(self, *, prompt: str, width: int, height: int, seconds: float, steps: int | None, seed: int,
                             first_id: str | None, last_id: str | None, video_vf: str | None, crf: int | None = None) -> dict:
        if first_id is None:
            raise RuntimeError("gateway backend の fl2va は最初のコマが必要です(最後のコマだけは native backend のみ)")
        body = {"backend": "h3", "mode": "flf2v" if last_id else "i2v",
                "params": {"prompt": prompt, "width": width, "height": height, "seconds": seconds, "seed": seed,
                           **({"steps": steps} if steps else {})},
                "extra": {}, "asset_ids": [first_id, *([last_id] if last_id else [])], "auto_load": True, "preset": self.preset}
        if video_vf:
            body["extra"]["video_vf"] = video_vf
        return await self._submit(body)

    async def download(self, relative_url: str, target: Path) -> None:
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.get(f"{self.base_url}{relative_url}")
            r.raise_for_status()
            target.write_bytes(r.content)
