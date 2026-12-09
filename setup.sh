#!/usr/bin/env bash
# Set up the project on macOS, Linux or Kaggle and run the tests:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; exit(sys.version_info < (3, 11))'; then PY=$c; break; fi
done
[ -z "$PY" ] && { echo "Python 3.11+ not found"; exit 1; }
echo "Using $PY"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -e ".[dev]" -q
[ -f .env ] || { cp .env.example .env; echo "Created .env: paste your Gemini key into it."; }
.venv/bin/python -m pytest -q
echo "All good. Activate with: source .venv/bin/activate"
