#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/tools/common.sh"

grep -q '^status=PASS$' "${ROOT}/PREFLIGHT_ACCEPTANCE.txt" 2>/dev/null \
    || hangang_die "Runtime preflight is incomplete; run ./scripts/04_validation_smoke.sh."
backend="$(read_locked_backend)"
resolve_submission_site
export CANS_WARMUP=5 CANS_ITERS=20 POISSON_WARMUP=5 POISSON_ITERS=20
export COMPARE_PERF_REPEATS=3

# NP256-only production campaign for Hangang GH200 (4 GPUs/node).
# PaScaL strong1024 NP1 observed OOM in prior pilot; strong2048 starts at NP16.
# Each listed point is a matched CaNS+PaScaL run, 1 rank per GPU.
# Larger NP values are deliberately absent (the package has a 256-GPU hard ceiling).
cases=(
  weak128:1 weak128:4 weak128:16 weak128:64 weak128:256
  weak192:1 weak192:4 weak192:16 weak192:64 weak192:256
  weak256:1 weak256:4 weak256:16 weak256:64 weak256:256
  weak512:1 weak512:4 weak512:16 weak512:64
)

check_dir="${ROOT}/static_validation/submission_check_np256_weak"
rm -rf "${check_dir}"
mkdir -p "${check_dir}"
for token in "${cases[@]}"; do
    problem="${token%:*}"
    np="${token##*:}"
    python3 "${ROOT}/tools/generate_case.py" generate \
        --problem "${problem}" --np "${np}" --backend "${backend}" \
        --gpus-per-node "${HANGANG_GPUS_PER_NODE}" \
        --out "${check_dir}/${problem}_np${np}" >/dev/null
done

SWEEP_ID="${WEAK_SWEEP_ID:-${HANGANG_SWEEP_ID:-weak_np256_$(date -u +%Y%m%dT%H%M%SZ)}}"
result_root="${ROOT}/results_hangang/${SWEEP_ID}"
log_root="${ROOT}/slurm_logs_hangang/${SWEEP_ID}"
mkdir -p "${result_root}" "${log_root}"
copy_setup_metadata "${result_root}"
{
    printf 'sweep_id=%s\n' "${SWEEP_ID}"
    printf 'kind=weak\n'
    printf 'backend=%s\n' "${backend}"
    printf 'weak128_np=1 4 16 64 256\n'
    printf 'weak192_np=1 4 16 64 256\n'
    printf 'weak256_np=1 4 16 64 256\n'
    printf 'weak512_np=1 4 16 64\n'
    printf 'decomposition=GRID_TABLE_near_square_np1_fixed_1\n'
    printf 'warmup=5\n'
    printf 'timed_solves=20\n'
    printf 'repeats=3\n'
    printf 'representative=median_of_three_rankmax_steady_state_averages\n'
} > "${result_root}/submission_manifest_weak.txt"

controller=(
    python3 "${ROOT}/tools/rolling_controller.py"
    --suite-root "${ROOT}"
    --sweep-id "${SWEEP_ID}"
    --backend "${backend}"
    --phase weak
    --cases "${cases[@]}"
    --max-active-jobs "${MAX_ACTIVE_JOBS}"
    --max-active-gpus "${MAX_ACTIVE_GPUS}"
    --poll-seconds "${POLL_SECONDS}"
    --stop-on-failure "${STOP_ON_FAILURE}"
)

controller_log="${log_root}/rolling_controller.log"
if [[ "${CONTROLLER_FOREGROUND:-0}" == 1 ]]; then
    "${controller[@]}" 2>&1 | tee "${controller_log}"
else
    nohup "${controller[@]}" > "${controller_log}" 2>&1 &
    pid=$!
    printf '%s\n' "${pid}" > "${result_root}/controller.pid"
    printf '[SUBMITTED] NP256 weak production sweep=%s controller_pid=%s cases=%s\n' "${SWEEP_ID}" "${pid}" "${#cases[@]}"
    printf '[MONITOR] tail -f %s\n' "${controller_log}"
    printf '[DONE MARKER] %s\n' "${result_root}/WEAK_SWEEP_STATUS (first line PASS)"
fi
