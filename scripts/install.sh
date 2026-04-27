#!/usr/bin/env bash
# Local installer for the RVM + Chroma Studio MVP.
#
# Usage:
#   ./install.sh             # full install (venv + deps + model)
#   ./install.sh --no-venv   # install into the active python instead
#   ./install.sh --no-model  # skip RVM weight download (~15 MB)
#
# Idempotent: re-running only refreshes whatever is missing.

set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
cd "$ROOT"

USE_VENV=1
DOWNLOAD_MODEL=1
for arg in "$@"; do
  case "$arg" in
    --no-venv)  USE_VENV=0 ;;
    --no-model) DOWNLOAD_MODEL=0 ;;
    -h|--help)
      sed -n '1,12p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg"; exit 2 ;;
  esac
done

ok()    { printf "\033[32m✔\033[0m  %s\n" "$1"; }
warn()  { printf "\033[33m!\033[0m  %s\n" "$1"; }
err()   { printf "\033[31m✘\033[0m  %s\n" "$1" >&2; }

# 1. Python ----------------------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
  err "python3 not found. Install Python 3.10+ first (https://www.python.org/)."
  exit 1
fi
PYV=$(python3 -c 'import sys; print("%d.%d"%sys.version_info[:2])')
ok  "python3 ${PYV} detected"

# 2. ffmpeg ----------------------------------------------------------------
if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg detected ($(ffmpeg -version | head -1 | awk '{print $3}'))"
else
  warn "ffmpeg not on PATH."
  case "$(uname -s)" in
    Linux*)   echo "  Install:  sudo apt install ffmpeg   (or yum / dnf)" ;;
    Darwin*)  echo "  Install:  brew install ffmpeg" ;;
    *)        echo "  Install:  https://ffmpeg.org/download.html" ;;
  esac
  echo "Continuing — chroma path will fail until ffmpeg is on PATH."
fi

# 3. Virtualenv ------------------------------------------------------------
if [[ "$USE_VENV" == "1" ]]; then
  if [[ ! -d .venv ]]; then
    python3 -m venv .venv
    ok "created .venv"
  fi
  # shellcheck disable=SC1091
  . .venv/bin/activate
  ok "activated .venv (python = $(which python))"
fi

# 4. pip deps --------------------------------------------------------------
python -m pip install --upgrade pip 2>/dev/null || true
python -m pip install -r requirements.txt
ok "installed requirements.txt"

# 5. RVM weights -----------------------------------------------------------
if [[ "$DOWNLOAD_MODEL" == "1" ]]; then
  if compgen -G "models/*.torchscript" >/dev/null; then
    ok "RVM checkpoint already present in models/"
  else
    python scripts/download_rvm_model.py --variant mobilenetv3 --precision fp32
    ok "RVM mobilenetv3 fp32 downloaded into models/"
  fi
fi

echo
ok "install complete"
echo
echo "Run the UI:"
if [[ "$USE_VENV" == "1" ]]; then
  echo "  source .venv/bin/activate"
fi
echo "  python app.py            # http://localhost:7860"
echo
echo "Or run a CLI render:"
echo "  python scripts/run_chroma_demo.py --help"
