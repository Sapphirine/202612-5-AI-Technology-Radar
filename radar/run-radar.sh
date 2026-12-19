#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$HOME/6893:$HOME/6893/pipeline:$HOME/6893/pipeline/full_scope"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/6893"
exec timeout --signal=TERM --kill-after=20s 220m nice -n 15 \
  "$HOME/6893/.venv-duckdb/bin/python" -m radar.pipeline --execute --refresh-inputs
