#!/usr/bin/env bash
set -Eeuo pipefail
TASK=/root/autodl-tmp/ei_reproduction_20261017
cd "$TASK/code"
# Atomic task-owned launch guard. Keep the lock directory as a launch receipt.
mkdir "$TASK/logs/seeds12.lock"
printf '%s\n' "$$" > "$TASK/logs/seeds12.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$TASK/logs/seeds12.exit"' EXIT
export EI_USE_SDPA=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PYTHON="$TASK/venv/bin/python"
printf 'Started seeds 1 and 2: %s\n' "$(date -Is)"
"$PYTHON" -c 'import json,pathlib; pathlib.Path("reproduction/active_pipeline.json").write_text(json.dumps({"name":"seeds12","seeds":[1,2],"log":"logs/seeds12.log","pid_file":"logs/seeds12.pid","exit_file":"logs/seeds12.exit"},indent=2)+"\n")'
for seed in 1 2; do
    printf 'Starting seed %s at %s\n' "$seed" "$(date -Is)"
    "$PYTHON" reproduce.py train --model cfp --device 0 --run-id "$seed" --seed "$seed"
    "$PYTHON" reproduce.py train --model oct --device 0 --run-id "$seed" --seed "$seed"
    ACCELERATE_MIXED_PRECISION=bf16 "$PYTHON" reproduce.py train --model fusion --device=-1 --run-id "$seed" --seed "$seed"
    "$PYTHON" reproduce.py test --device 0 --run-id "$seed"
    printf 'Completed seed %s at %s\n' "$seed" "$(date -Is)"
done
"$PYTHON" reproduction/summarize_runs.py
printf 'Completed seeds 1 and 2: %s\n' "$(date -Is)"
