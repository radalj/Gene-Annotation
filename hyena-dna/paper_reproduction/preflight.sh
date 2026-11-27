#!/usr/bin/env bash
# Exercise the exact launch command for every recipe without allocating a GPU.
set -euo pipefail
run=${1:?Usage: preflight.sh RUN_DIRECTORY [full|audit-only]}
mode=${2:-full}
if [[ "$mode" == full ]]; then
    for benchmark in cohn ensembl; do
        for index in {0..11}; do
            SLURM_ARRAY_TASK_ID=$index bash "$run/code/run.sh" "$run" "$benchmark" config-check
            printf 'CLI config passed: %s candidate %s\n' "$benchmark" "$index"
        done
    done
    "$run/env/bin/python" "$run/code/validate_config.py" "$run"
elif [[ "$mode" == audit-only ]]; then
    test -f "$run/CLI_PREFLIGHT_OK"
else
    exit 2
fi
"$run/env/bin/python" "$run/code/test_paper_audit.py" -v
touch "$run/CLI_PREFLIGHT_OK" "$run/AUDIT_CHECK_OK"
