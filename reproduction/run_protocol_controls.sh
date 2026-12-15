#!/usr/bin/env bash
set -Eeuo pipefail
TASK=/root/autodl-tmp/ei_reproduction_20261017
CODE="$TASK/code"
PY="$TASK/venv/bin/python"
NAME=protocol_controls_20261018
cd "$CODE"
mkdir "$TASK/logs/$NAME.lock"
printf '%s\n' "$$" > "$TASK/logs/$NAME.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$TASK/logs/protocol_controls_20261018.exit"; exit "$rc"' EXIT
test -f "$TASK/logs/AUTO_SHUTDOWN_DISABLED"
export EI_USE_SDPA=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('reproduction/server_policy.json')
assert json.loads(p.read_text())['auto_shutdown_enabled'] is False
active={'name':'protocol_controls_20261018','pid_file':'logs/protocol_controls_20261018.pid',
        'exit_file':'logs/protocol_controls_20261018.exit','log':'logs/protocol_controls_20261018.log',
        'output_roots':['out','protocol_controls_20261018/outputs'],
        'completed_roots':['code/reproduction/completed','code/reproduction/protocol_controls_20261018/completed'],
        'auto_shutdown':False}
Path('reproduction/active_pipeline.json').write_text(json.dumps(active,indent=2)+'\n')
PY
for seed in 0 1 2; do
  for stage in cfp oct fusion; do
    printf '\nSTART historical_cyclic_nll %s seed=%s %s\n' "$stage" "$seed" "$(date -Is)"
    if [ "$stage" = fusion ]; then
      ACCELERATE_MIXED_PRECISION=bf16 "$PY" reproduction/protocol_control.py train --arm historical_cyclic_nll --stage "$stage" --seed "$seed"
    else
      "$PY" reproduction/protocol_control.py train --arm historical_cyclic_nll --stage "$stage" --seed "$seed"
    fi
  done
done
for seed in 0 1 2; do
  printf '\nSTART cosine_legacy_gate_ce fusion seed=%s %s\n' "$seed" "$(date -Is)"
  ACCELERATE_MIXED_PRECISION=bf16 "$PY" reproduction/protocol_control.py train --arm cosine_legacy_gate_ce --stage fusion --seed "$seed"
done
"$PY" reproduction/protocol_control.py summarize
printf '\nALL CONTROLS COMPLETE; SERVER LEFT ON %s\n' "$(date -Is)"
