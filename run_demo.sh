#!/usr/bin/env bash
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
# デモ用 GUI(:8795)。H3FAST_BACKEND=native(既定、常駐エンジン)/ gateway(diffusers-movie-server 経由、暫定)。
set -euo pipefail
cd "$(dirname "$0")"
# native(既定)はエンジンの venv(comfy-kitchen / flash-attn-4 など)、gateway は r-n-v の venv で足りる
if [ "${H3FAST_BACKEND:-native}" = "native" ]; then
  PY="${H3FAST_PYTHON:-$HOME/diffusers-movie-server/backends/minimax-h3/venv/bin/python}"
else
  PY="${H3FAST_PYTHON:-$HOME/realtime-narration-video/.venv/bin/python}"
fi
exec "$PY" -m uvicorn h3fast.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8795}"
