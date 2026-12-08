#!/usr/bin/env bash
# デモ用 GUI(:8795)。生成は diffusers-movie-server の gateway(:8630)経由(暫定)。Python は当面 r-n-v の venv を借りる。
set -euo pipefail
cd "$(dirname "$0")"
PY="${H3FAST_PYTHON:-$HOME/realtime-narration-video/.venv/bin/python}"
exec "$PY" -m uvicorn h3fast.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8795}"
