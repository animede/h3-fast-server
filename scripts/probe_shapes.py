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
"""形(解像度)を変えたときの t2va の時間と VRAM(2026-12-09)。長辺 768 / 1024 を標準にできるかの実測。
各形を 2 回(1 回目は Sol の未知の形の JIT を含む、2 回目が定常)。最後に現行 352×640 を同条件で 1 本。
使い方: venv/bin/python scripts/probe_shapes.py <out_dir> [WxH ...]   (GPU0 を単独で使う。デモは止めておく)
形を並べると既定の一覧の代わりにそれを測る。予算(max_tokens)はその形が入るまで自動で広げる(32GB に収まるかを見るための実測なので)。"""
import json
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("probe")
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-1000/probe_shapes"); out_dir.mkdir(parents=True, exist_ok=True)

from h3fast import config as C  # noqa: E402
from h3fast.engine import DEVICE, FastEngine, _gpu  # noqa: E402

SHAPES = [(768, 448), (448, 768), (1024, 576), (576, 1024), (640, 352), (352, 640)]  # H3 は 32 の倍数のみ
if len(sys.argv) > 2:
    SHAPES = [tuple(int(v) for v in a.lower().split("x")) for a in sys.argv[2:]]
PROMPT = ("A red vintage car drives along a coastal road at golden hour, waves crashing on the rocks below, "
          "the camera follows from a low angle. Engine hum and ocean waves.")
PROMPT_V = ("A woman in a yellow raincoat walks through a rainy Tokyo alley at night, neon signs reflecting in puddles, "
            "camera slowly tracking beside her. Sound of rain and distant traffic.")
SECONDS, SEED = 7.25, 11

prof = C.PROFILES["32gb-blackwell"]   # 形は 32 の倍数なら自由(2026-12-09 以降)
need = max((w // 16) * (h // 16) * prof.pad_t_for(SECONDS) for w, h in SHAPES)
if need > prof.max_tokens:
    import dataclasses
    prof = dataclasses.replace(prof, max_tokens=need)
    log.info("max_tokens を %d に広げて測る", need)
eng = FastEngine(prof)
res = {"load": eng.load(), "runs": []}
log.info("[after_load] %s", _gpu())

for (w, h) in SHAPES:
    for rnd in range(2):
        tag = f"{w}x{h}_r{rnd}"
        torch.cuda.synchronize(DEVICE); torch.cuda.empty_cache()
        try:
            r = eng.generate_t2va(prompt=PROMPT if w >= h else PROMPT_V, seconds=SECONDS, seed=SEED, out=out_dir / f"{tag}.mp4",
                                  width=w, height=h)
            r = {k: v for k, v in r.items() if k != "mp4_path"}
            r.update(shape=f"{w}x{h}", round=rnd, ok=True, resident_after_gb=round(torch.cuda.memory_allocated(DEVICE) / 1e9, 2))
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize(DEVICE); torch.cuda.empty_cache()
            r = {"shape": f"{w}x{h}", "round": rnd, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}",
                 "peak_vram_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2)}
            log.error("%s failed: %s", tag, r["error"])
        log.info("RESULT %s", json.dumps(r, ensure_ascii=False))
        res["runs"].append(r)
        (out_dir / "probe_shapes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        if not r["ok"]:
            break
log.info("DONE")
