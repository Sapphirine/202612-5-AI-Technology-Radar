#!/usr/bin/env bash
# Run each suite separately because the collectors and study use sibling imports.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export RADAR_TEST_PROJECT="$PWD"
export PYTHONPATH="$PWD:$PWD/study:$PWD/pipeline:$PWD/pipeline/full_scope:$PWD/radar:$PWD/dashboard"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for suite in pipeline pipeline/full_scope study study/complex_modeling radar dashboard web_deploy; do
  printf '\nTesting %s\n' "$suite"
  python -m unittest discover -s "$suite" -p 'tests_*.py'
done
python study/complex_modeling/reproduce.py
python study/older_history/verify.py
python -m demo.verify
python -m dashboard.check_demo
