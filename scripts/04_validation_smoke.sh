#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/tools/common.sh"

[[ -f "${ROOT}/BUILD_COMPLETED" ]] || hangang_die "Build is incomplete; run make from the package root."
backend="$(read_locked_backend)"
probe="$(latest_probe_path || true)"
[[ -n "${probe}" && -f "${probe}.accepted" ]] \
    || hangang_die "Accepted GH200 compute probe is missing; run ./scripts/01_probe_hangang.sh."
command -v sbatch >/dev/null 2>&1 || hangang_die "Slurm sbatch is unavailable."
resolve_submission_site

SMOKE_NP="${SMOKE_NP:-${HANGANG_GPUS_PER_NODE}}"
compute_resources "${SMOKE_NP}"
SMOKE_ID="${SMOKE_ID:-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
result_root="${ROOT}/results_hangang/${SMOKE_ID}"
case_dir="${result_root}/strong512/np${SMOKE_NP}"
log_dir="${ROOT}/slurm_logs_hangang/${SMOKE_ID}"
mkdir -p "${result_root}" "${log_dir}"
copy_setup_metadata "${result_root}"

args=(
    --parsable --wait
    --job-name="hangang_smoke_np${SMOKE_NP}"
    --output="${log_dir}/smoke_%j.log"
    --error="${log_dir}/smoke_%j.log"
)
append_site_sbatch_args args
append_resource_sbatch_args args "${SMOKE_NP}" "${HANGANG_WALLTIME_SMALL}"
args+=(--export="ALL,SUITE_ROOT=${ROOT},SWEEP_ID=${SMOKE_ID},PROBLEM=strong512,NP=${SMOKE_NP},BACKEND=${backend},RUN_MODE=smoke,COMPARE_PERF_REPEATS=1,CANS_WARMUP=2,CANS_ITERS=3,POISSON_DEBUG_WARMUP=2,POISSON_WARMUP=2,POISSON_ITERS=3,EXPECTED_NODES=${HANGANG_NODES},EXPECTED_TASKS_PER_NODE=${HANGANG_TASKS_PER_NODE}")

hangang_log "Submitting one-node paired validation smoke with backend=${backend}."
sbatch "${args[@]}" "${ROOT}/slurm/run_paired_case.slurm" strong512 "${SMOKE_NP}"
[[ -f "${case_dir}/CASE_COMPLETED" ]] \
    || hangang_die "Paired validation did not complete: ${case_dir}."
grep -Fq '[PASS] 1 rank / 1 GPU mapping' "${case_dir}/rank_gpu_map.txt"
grep -Fq '[PASS] CUDA-aware MPI device-buffer test' "${case_dir}/rank_gpu_map.txt"

acceptance="${ROOT}/PREFLIGHT_ACCEPTANCE.txt"
{
    printf 'status=PASS\n'
    printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'smoke_result=%s\n' "${case_dir}"
    printf 'backend=%s\n' "${backend}"
    printf '[PASS] aarch64/Grace environment identified\n'
    printf '[PASS] GH200 identified\n'
    printf '[PASS] compute capability 9.0\n'
    printf '[PASS] expected HBM visible\n'
    printf '[PASS] 1 rank / 1 GPU mapping\n'
    printf '[PASS] CUDA-aware MPI device-buffer test\n'
    printf '[PASS] shared cuDecomp build\n'
    printf '[PASS] CaNS build\n'
    printf '[PASS] PaScaL build\n'
    printf '[PASS] 1-node validation\n'
    printf '[PASS] backend bake-off\n'
    printf '[PASS] BACKEND_LOCKED generated\n'
} > "${acceptance}"
cp "${acceptance}" "${result_root}/PREFLIGHT_ACCEPTANCE.txt"
printf '[PASS] Hangang runtime preflight and paired smoke validation completed.\n'
printf '[INFO] %s\n' "${acceptance}"
