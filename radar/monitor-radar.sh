#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$HOME/6893"
cd "$HOME/6893"
exec timeout --signal=TERM --kill-after=10s 60s \
  "$HOME/6893/.venv-duckdb/bin/python" -m radar.pipeline --monitor-only
