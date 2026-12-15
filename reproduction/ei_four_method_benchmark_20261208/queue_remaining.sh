#!/usr/bin/env bash
# Run the available seed-0 comparisons sequentially on the single server GPU.
set -u
export PYTHONUNBUFFERED=1
cd -- "$(dirname -- "$0")"
python="$1"

while ! grep -q '^EXIT_CODE=' fgdl_launcher.log; do
    if ! kill -0 "$(cat fgdl.pid)" 2>/dev/null; then
        echo "FGDL_LAUNCHER_DISAPPEARED"
        break
    fi
    sleep 15
done

log_job() {
    local name="$1"
    shift
    local rc=0
    "$@" >"$name.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$name.exit"
    printf '%s EXIT=%s\n' "$name" "$rc"
    return "$rc"
}

export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ $(cat oph_smoke_retry.exit) == 0 ]]; then
    log_job oph_seed0 "$python" -B -u run_ophfusion.py --output oph_seed0 --seed 0
else
    echo "OphFusionNet pending successful smoke verification"
fi
log_job tdsf_seed0 "$python" -B -u run_tdsf.py --output tdsf_seed0 --seed 0
if [[ -s weights/RETFound_cfp_weights.pth && -s weights/RETFound_oct_weights.pth ]]; then
    if log_job lora_smoke0 "$python" -B -u run_lora_dcca.py --output lora_smoke0 --seed 0 --smoke; then
        log_job lora_seed0 "$python" -B -u run_lora_dcca.py --output lora_seed0 --seed 0
    fi
else
    echo "LoRA-DCCA waiting for the original CFP and OCT checkpoints"
fi
