#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$HOME/6893"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/6893"
exec timeout --signal=TERM --kill-after=10s 240s nice -n 19 \
  "$HOME/6893/.venv-duckdb/bin/python" -m radar.lab_refresh --execute
