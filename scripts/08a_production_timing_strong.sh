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
  strong256:1 strong256:2 strong256:4 strong256:8 strong256:16 strong256:32 strong256:64 strong256:128 strong256:256
  strong512:1 strong512:2 strong512:4 strong512:8 strong512:16 strong512:32 strong512:64 strong512:128 strong512:256
  strong1024:2 strong1024:4 strong1024:8 strong1024:16 strong1024:32 strong1024:64 strong1024:128 strong1024:256
  strong2048:16 strong2048:32 strong2048:64 strong2048:128 strong2048:256
)

check_dir="${ROOT}/static_validation/submission_check_np256_strong"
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

SWEEP_ID="${STRONG_SWEEP_ID:-${HANGANG_SWEEP_ID:-strong_np256_$(date -u +%Y%m%dT%H%M%SZ)}}"
result_root="${ROOT}/results_hangang/${SWEEP_ID}"
log_root="${ROOT}/slurm_logs_hangang/${SWEEP_ID}"
mkdir -p "${result_root}" "${log_root}"
copy_setup_metadata "${result_root}"
{
    printf 'sweep_id=%s\n' "${SWEEP_ID}"
    printf 'kind=strong\n'
    printf 'backend=%s\n' "${backend}"
    printf 'strong256_np=1 2 4 8 16 32 64 128 256\n'
    printf 'strong512_np=1 2 4 8 16 32 64 128 256\n'
    printf 'strong1024_np=2 4 8 16 32 64 128 256\n'
    printf 'strong2048_np=16 32 64 128 256\n'
    printf 'decomposition=GRID_TABLE_near_square_np1_fixed_1\n'
    printf 'warmup=5\n'
    printf 'timed_solves=20\n'
    printf 'repeats=3\n'
    printf 'representative=median_of_three_rankmax_steady_state_averages\n'
} > "${result_root}/submission_manifest_strong.txt"

controller=(
    python3 "${ROOT}/tools/rolling_controller.py"
    --suite-root "${ROOT}"
    --sweep-id "${SWEEP_ID}"
    --backend "${backend}"
    --phase strong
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
    printf '[SUBMITTED] NP256 strong production sweep=%s controller_pid=%s cases=%s\n' "${SWEEP_ID}" "${pid}" "${#cases[@]}"
    printf '[MONITOR] tail -f %s\n' "${controller_log}"
    printf '[DONE MARKER] %s\n' "${result_root}/STRONG_SWEEP_STATUS (first line PASS)"
fi
