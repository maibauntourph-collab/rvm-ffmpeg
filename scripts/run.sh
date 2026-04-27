#!/usr/bin/env bash
# Activate venv if present, then launch the Gradio UI.
set -e
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi
exec python app.py "$@"
