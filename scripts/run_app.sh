#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

PYTHONPYCACHEPREFIX="${PWD}/.pycache" "$PYTHON" scripts/dev_launcher.py "$@"
