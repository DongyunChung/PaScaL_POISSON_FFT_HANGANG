#!/bin/bash
set -euo pipefail

: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${BAKEOFF_ID:?BAKEOFF_ID is required}"
: "${BAKEOFF_NP:?BAKEOFF_NP is required}"
: "${BAKEOFF_BACKENDS:?BAKEOFF_BACKENDS is required}"

passed=0
backend_list="${BAKEOFF_BACKENDS//:/ }"
for backend in ${backend_list}; do
    result_dir="${SUITE_ROOT}/results_hangang/${BAKEOFF_ID}/backend_bakeoff/np${BAKEOFF_NP}/backend/${backend}"
    mkdir -p "${result_dir}"
    set +e
    SUITE_ROOT="${SUITE_ROOT}" \
    SWEEP_ID="${BAKEOFF_ID}" \
    PROBLEM=strong512 \
    NP="${BAKEOFF_NP}" \
    BACKEND="${backend}" \
    RUN_MODE=profile \
    RESULT_BASE_OVERRIDE="${result_dir}" \
    CANS_WARMUP="${BAKEOFF_WARMUP:-2}" \
    POISSON_DEBUG_WARMUP="${BAKEOFF_WARMUP:-2}" \
        bash "${SUITE_ROOT}/slurm/run_paired_case.slurm" strong512 "${BAKEOFF_NP}" \
        > "${result_dir}/batch.log" 2>&1
    rc=$?
    set -e
    if (( rc == 0 )) && [[ -f "${result_dir}/PROFILE_COMPLETED" ]]; then
        printf 'PASS\n' > "${result_dir}/BAKEOFF_STATUS"
        passed=$((passed + 1))
    else
        printf 'FAIL exit_code=%s\n' "${rc}" > "${result_dir}/BAKEOFF_STATUS"
    fi
done

(( passed > 0 )) || {
    echo "[ERROR] No backend passed at NP=${BAKEOFF_NP}." >&2
    exit 1
}
printf '[PASS] NP=%s backend candidates passed=%s\n' "${BAKEOFF_NP}" "${passed}"
