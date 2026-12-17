#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/tools/common.sh"

[[ -f "${ROOT}/BUILD_COMPLETED" ]] || hangang_die "Build is incomplete; run make from the package root."
command -v sbatch >/dev/null 2>&1 || hangang_die "Slurm sbatch is unavailable."
resolve_submission_site

BAKEOFF_MPI_SIZES="${BAKEOFF_MPI_SIZES:-4 64 256}"
BAKEOFF_BACKENDS="${BAKEOFF_BACKENDS:-mpi_a2a mpi_p2p_pl nccl_pl}"
if [[ "${HANGANG_ENABLE_NVSHMEM:-0}" == 1 ]] && [[ " ${BAKEOFF_BACKENDS} " != *' nvshmem_pl '* ]]; then
    BAKEOFF_BACKENDS="${BAKEOFF_BACKENDS} nvshmem_pl"
fi
BAKEOFF_ID="${BAKEOFF_ID:-backend_$(date -u +%Y%m%dT%H%M%SZ)}"
# Slurm uses commas to separate --export entries, so pass the backend list
# with a colon delimiter and expand it inside the batch script.
BAKEOFF_BACKENDS_EXPORT="${BAKEOFF_BACKENDS// /:}"
BAKEOFF_ROOT="${ROOT}/results_hangang/${BAKEOFF_ID}/backend_bakeoff"
mkdir -p "${BAKEOFF_ROOT}" "${ROOT}/slurm_logs_hangang/${BAKEOFF_ID}"
copy_setup_metadata "${ROOT}/results_hangang/${BAKEOFF_ID}"

for np in ${BAKEOFF_MPI_SIZES}; do
    compute_resources "${np}"
    walltime="${HANGANG_WALLTIME_SMALL}"
    (( np > 64 )) && walltime="${HANGANG_WALLTIME_LARGE}"
    log="${ROOT}/slurm_logs_hangang/${BAKEOFF_ID}/bakeoff_np${np}_%j.log"
    args=(--parsable --wait --job-name="bake_np${np}" --output="${log}" --error="${log}")
    append_site_sbatch_args args
    append_resource_sbatch_args args "${np}" "${walltime}"
    args+=(--export="ALL,SUITE_ROOT=${ROOT},BAKEOFF_ID=${BAKEOFF_ID},BAKEOFF_NP=${np},BAKEOFF_BACKENDS=${BAKEOFF_BACKENDS_EXPORT},EXPECTED_NODES=${HANGANG_NODES},EXPECTED_TASKS_PER_NODE=${HANGANG_TASKS_PER_NODE}")
    hangang_log "Backend bake-off NP=${np}: ${BAKEOFF_BACKENDS}"
    sbatch "${args[@]}" "${ROOT}/slurm/run_backend_bakeoff.slurm"
done

python3 "${ROOT}/tools/select_backend.py" \
    --root "${BAKEOFF_ROOT}" \
    --points "${BAKEOFF_MPI_SIZES}" \
    --candidates "${BAKEOFF_BACKENDS}" \
    --output "${ROOT}/BACKEND_LOCKED.txt"
cp "${ROOT}/BACKEND_LOCKED.txt" "${ROOT}/results_hangang/${BAKEOFF_ID}/BACKEND_LOCKED.txt"
printf '[PASS] Official sweeps will use one backend from %s.\n' "${ROOT}/BACKEND_LOCKED.txt"
