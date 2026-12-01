#!/usr/bin/env bash
# Start the Campus AI voice assistant.
#   ./run.sh              -> http://localhost:12000
#   PORT=12001 ./run.sh   -> exposed sandbox port
set -euo pipefail

PORT="${PORT:-12000}"
HOST="${HOST:-0.0.0.0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "No .venv found, creating one…"
  python -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install --quiet -r "$ROOT/requirements.txt"
fi

cd "$ROOT/voice-agent"
exec env PORT="$PORT" HOST="$HOST" "$PYTHON" -m uvicorn server:app --host "$HOST" --port "$PORT"
