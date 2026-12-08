#!/usr/bin/env bash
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
