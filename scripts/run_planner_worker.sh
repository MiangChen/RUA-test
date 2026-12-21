#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/.venv-planner/lib/python3.11/site-packages:$ROOT"
exec "$ROOT/.venv-planner/bin/python" "$@"
