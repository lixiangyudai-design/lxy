#!/usr/bin/env bash
set -Eeuo pipefail
TASK=/root/autodl-tmp/ei_reproduction_20261017
cd "$TASK/code"
export EI_USE_SDPA=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PYTHON="$TASK/venv/bin/python"
trap 'rc=$?; printf "%s\n" "$rc" > "$TASK/logs/seed0.exit"' EXIT
printf 'Started %s\n' "$(date -Is)"
"$PYTHON" reproduce.py train --model cfp --device 0 --run-id 0 --seed 0
"$PYTHON" reproduce.py train --model oct --device 0 --run-id 0 --seed 0
ACCELERATE_MIXED_PRECISION=bf16 "$PYTHON" reproduce.py train --model fusion --device=-1 --run-id 0 --seed 0
"$PYTHON" reproduce.py test --device 0 --run-id 0
printf 'Completed %s\n' "$(date -Is)"
