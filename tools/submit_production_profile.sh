#!/bin/bash
set -euo pipefail

PROFILE_TOOL="${1:-}"
case "${PROFILE_TOOL}" in
    nsys|ncu_basic|ncu_hotspot) ;;
    *) echo "[ERROR] usage: $0 {nsys|ncu_basic|ncu_hotspot}" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/tools/common.sh"
# shellcheck disable=SC1091
source "${ROOT}/production_profile_case.conf"

[[ -f "${ROOT}/BUILD_COMPLETED" ]] || hangang_die "Build is incomplete; run make from the package root."
grep -q '^status=PASS$' "${ROOT}/PREFLIGHT_ACCEPTANCE.txt" 2>/dev/null \
    || hangang_die "Runtime preflight is incomplete; run ./scripts/04_validation_smoke.sh."
command -v sbatch >/dev/null 2>&1 || hangang_die "Slurm sbatch is unavailable."
resolve_submission_site

case "${PROFILE_PROBLEM}" in
    strong512|strong1024|strong2048|weak256|weak512) ;;
    *) hangang_die "Unsupported PROFILE_PROBLEM=${PROFILE_PROBLEM}." ;;
esac
[[ "${PROFILE_NP}" =~ ^[1-9][0-9]*$ ]] || hangang_die "PROFILE_NP must be a positive integer."
[[ "${PROFILE_PRE_SOLVES}" =~ ^[0-9]+$ ]] || hangang_die "PROFILE_PRE_SOLVES must be a nonnegative integer."
[[ "${PROFILE_RANK}" =~ ^[0-9]+$ ]] || hangang_die "PROFILE_RANK must be a nonnegative integer."
(( PROFILE_RANK < PROFILE_NP )) || hangang_die "PROFILE_RANK=${PROFILE_RANK} must be smaller than PROFILE_NP=${PROFILE_NP}."
[[ "${NCU_HOTSPOT_LAUNCH_COUNT}" =~ ^[0-9]+$ ]] || hangang_die "NCU_HOTSPOT_LAUNCH_COUNT must be >= 0."

# Validate the requested decomposition/grid before touching Slurm.
CHECK_DIR="${ROOT}/static_validation/production_profile_submission_check"
rm -rf "${CHECK_DIR}"
python3 "${ROOT}/tools/generate_case.py" generate \
    --problem "${PROFILE_PROBLEM}" --np "${PROFILE_NP}" --backend "${PROFILE_BACKEND}" \
    --gpus-per-node "${HANGANG_GPUS_PER_NODE}" --out "${CHECK_DIR}" >/dev/null

compute_resources "${PROFILE_NP}"
PROFILE_RUN_ID="${PROFILE_RUN_ID:-prod_${PROFILE_TOOL}_${PROFILE_PROBLEM}_np${PROFILE_NP}_$(date -u +%Y%m%dT%H%M%SZ)}"
RESULT_ROOT="${ROOT}/profiles_hangang/${PROFILE_RUN_ID}"
LOG_ROOT="${ROOT}/slurm_logs_hangang/${PROFILE_RUN_ID}"
mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}"
copy_setup_metadata "${RESULT_ROOT}"
cp "${ROOT}/production_profile_case.conf" "${RESULT_ROOT}/production_profile_case.conf"

{
    printf 'profile_run_id=%s\n' "${PROFILE_RUN_ID}"
    printf 'tool=%s\n' "${PROFILE_TOOL}"
    printf 'problem=%s\n' "${PROFILE_PROBLEM}"
    printf 'np=%s\n' "${PROFILE_NP}"
    printf 'nodes=%s\n' "${HANGANG_NODES}"
    printf 'tasks_per_node=%s\n' "${HANGANG_TASKS_PER_NODE}"
    printf 'backend=%s\n' "${PROFILE_BACKEND}"
    printf 'profile_pre_solves=%s\n' "${PROFILE_PRE_SOLVES}"
    printf 'captured_solve=one_only\n'
    printf 'official_timing_equivalent_position=%s\n' "$((PROFILE_PRE_SOLVES + 1))"
    printf 'ncu_profile_rank=%s\n' "${PROFILE_RANK}"
    printf 'ncu_hotspot_launch_count=%s\n' "${NCU_HOTSPOT_LAUNCH_COUNT}"
} > "${RESULT_ROOT}/submission_manifest.txt"

args=(
    --parsable
    --job-name="hg_${PROFILE_TOOL}_${PROFILE_PROBLEM}_n${PROFILE_NP}"
    --output="${LOG_ROOT}/${PROFILE_TOOL}_%j.log"
    --error="${LOG_ROOT}/${PROFILE_TOOL}_%j.log"
)
append_site_sbatch_args args
append_resource_sbatch_args args "${PROFILE_NP}" "${HANGANG_WALLTIME_LARGE}"

# Slurm --export cannot safely carry arbitrary regex punctuation; the worker
# re-sources production_profile_case.conf and receives only simple overrides.
args+=(--export="ALL,SUITE_ROOT=${ROOT},PROFILE_RUN_ID=${PROFILE_RUN_ID},PROFILE_TOOL=${PROFILE_TOOL},PROFILE_PROBLEM=${PROFILE_PROBLEM},PROFILE_NP=${PROFILE_NP},PROFILE_BACKEND=${PROFILE_BACKEND},PROFILE_PRE_SOLVES=${PROFILE_PRE_SOLVES},PROFILE_RANK=${PROFILE_RANK},NCU_HOTSPOT_LAUNCH_COUNT=${NCU_HOTSPOT_LAUNCH_COUNT},EXPECTED_NODES=${HANGANG_NODES},EXPECTED_TASKS_PER_NODE=${HANGANG_TASKS_PER_NODE}")

printf '[SUBMITTING] tool=%s problem=%s NP=%s backend=%s nodes=%s profile_solve=%s/%s\n' \
    "${PROFILE_TOOL}" "${PROFILE_PROBLEM}" "${PROFILE_NP}" "${PROFILE_BACKEND}" \
    "${HANGANG_NODES}" "$((PROFILE_PRE_SOLVES + 1))" "$((PROFILE_PRE_SOLVES + 1))"
if [[ "${PROFILE_TOOL}" == ncu_* ]]; then
    printf '[NCU] profiling only MPI rank %s; all other ranks participate uninstrumented.\n' "${PROFILE_RANK}"
else
    printf '[NSYS] profiling every MPI rank with rank-unique .nsys-rep files.\n'
fi
jobid="$(sbatch "${args[@]}" "${ROOT}/slurm/run_production_profile_case.slurm")"
jobid="${jobid%%;*}"
printf '[SUBMITTED] job_id=%s\n' "${jobid}"
printf '[LOG] %s/%s_%s.log\n' "${LOG_ROOT}" "${PROFILE_TOOL}" "${jobid}"
printf '[RESULT] %s\n' "${RESULT_ROOT}"
