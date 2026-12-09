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
"""全プリセット × 使える長さの級を一度 prepare して、Sol の実行体の自動調整(quack の GEMM 調整・Triton のカーネル)をディスクに残す。
結果は ~/.quack/cache と ~/.triton/cache(その OS ユーザーのホーム)に残り、再起動後も効く。済んでいる組は 1〜3s で抜けるので何度走らせてもよい。
やり直しが要るのは torch / Triton / quack / cutlass の更新、GPU の変更、キャッシュを消したとき、別の OS ユーザーで動かすとき。
使い方: venv/bin/python scripts/prewarm_presets.py [--only 16:9-768,9:16-768] [--extra 704x384:7.25,...]   (GPU0 を単独で使う。デモは止めておく)
初めての形は 1 組 40〜90s なので、全プリセット(今の予算で 12 組 × 級)は 10〜20 分かかる。"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("prewarm")

from h3fast import config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="32gb-blackwell")
ap.add_argument("--only", default="", help="プリセット id をコンマ区切り(省略で全部)")
ap.add_argument("--extra", default="", help="プリセット以外の形 幅x高さ:秒 をコンマ区切り")
ap.add_argument("--out", default="", help="結果の json")
args = ap.parse_args()

prof = C.PROFILES[args.profile]
targets: list[tuple[int, int, float]] = []   # (幅, 高さ, 秒)。級ごとに 1 つ
only = {s.strip() for s in args.only.split(",") if s.strip()}
for pr in C.PRESETS.values():
    if only and pr.id not in only:
        continue
    w, h = pr.gen
    for sec, t in prof.length_classes:
        if (w // 16) * (h // 16) * t <= prof.max_tokens:
            targets.append((w, h, sec))
for item in (s.strip() for s in args.extra.split(",") if s.strip()):
    wh, sec = item.split(":")
    w, h = (int(v) for v in wh.lower().split("x"))
    targets.append((w, h, float(sec)))
# 同じ (T,H,W) は 1 回でよい
seen, uniq = set(), []
for w, h, sec in targets:
    key = (prof.pad_t_for(sec), h // 16, w // 16)
    if key not in seen:
        seen.add(key); uniq.append((w, h, sec))
log.info("%d 組を暖機する: %s", len(uniq), ", ".join(f"{w}x{h}@{sec}" for w, h, sec in uniq))

from h3fast.engine import FastEngine, _gpu  # noqa: E402

eng = FastEngine(prof)
info = eng.load()
log.info("[after_load] %s %s", info, _gpu())
results = []
import torch  # noqa: E402

for w, h, sec in uniq:
    torch.cuda.reset_peak_memory_stats()
    r = eng.prepare(w, h, sec, park=True)   # 構築の間 transformer を退避(常駐 22.7 → 8.8GB)
    r["build_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)   # この 1 組の構築のピーク(退避後の常駐 + 作業領域 + 自動調整の一時)
    r["first_time"] = r["sol_build_s"] > 15   # 自動調整が走った(キャッシュに無かった)目安
    log.info("RESULT %s", json.dumps(r, ensure_ascii=False))
    results.append(r)
summary = {"profile": prof.name, "count": len(results), "first_time": sum(r["first_time"] for r in results),
           "total_s": round(sum(r["total_s"] for r in results), 1), "results": results}
log.info("DONE %d 組(初めて %d 組)、計 %.0fs", summary["count"], summary["first_time"], summary["total_s"])
if args.out:
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
