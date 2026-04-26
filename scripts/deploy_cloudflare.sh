#!/usr/bin/env bash
# Launch the Gradio UI behind a Cloudflare Tunnel.
#
# Two modes:
#   1. **Quick Tunnel** (no auth, ad-hoc URL like https://*.trycloudflare.com)
#        deploy_cloudflare.sh
#   2. **Named Tunnel** (uses an existing tunnel UUID + credentials.json)
#        TUNNEL_NAME=my-tunnel deploy_cloudflare.sh
#
# Requirements:
#   - cloudflared binary on PATH (https://github.com/cloudflare/cloudflared)
#       Linux:  sudo apt install cloudflared   *or*
#               curl -L -o /usr/local/bin/cloudflared \
#                 https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
#                 && chmod +x /usr/local/bin/cloudflared
#       macOS:  brew install cloudflare/cloudflare/cloudflared
#       Windows: winget install --id Cloudflare.cloudflared
#
# The Cloudflare binary itself is the only thing that needs internet.
# Once installed, downstream invocations only need outbound to *.cloudflare.com.

set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
cd "$ROOT"

PORT="${PORT:-7860}"
HOST="${HOST:-127.0.0.1}"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "error: cloudflared not on PATH. See top of $0 for install instructions." >&2
  exit 1
fi

echo "[deploy] launching Gradio UI on ${HOST}:${PORT}"
GRADIO_SERVER_NAME="$HOST" GRADIO_SERVER_PORT="$PORT" python3 app.py &
APP_PID=$!
trap 'echo "[deploy] stopping..."; kill $APP_PID 2>/dev/null || true' EXIT

# Wait until the local UI answers.
for i in $(seq 1 30); do
  if curl -sf "http://${HOST}:${PORT}/" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [[ -n "${TUNNEL_NAME:-}" ]]; then
  echo "[deploy] starting named Cloudflare tunnel: $TUNNEL_NAME"
  cloudflared tunnel --url "http://${HOST}:${PORT}" run "$TUNNEL_NAME"
else
  echo "[deploy] starting quick Cloudflare tunnel..."
  cloudflared tunnel --url "http://${HOST}:${PORT}"
fi
