#!/bin/bash
set -euo pipefail

PROBLEM="${1:-${PROBLEM:-}}"
NP="${2:-${NP:-}}"
: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${SWEEP_ID:?SWEEP_ID is required}"
: "${PROBLEM:?problem is required}"
: "${NP:?NP is required}"
: "${BACKEND:?BACKEND is required}"

cd "${SUITE_ROOT}"
# shellcheck disable=SC1091
source "${SUITE_ROOT}/tools/common.sh"
HANGANG_ENV_QUIET=1
export HANGANG_ENV_QUIET
# shellcheck disable=SC1091
source "${SUITE_ROOT}/scripts/load_hangang_env.sh"

compute_resources "${NP}"
EXPECTED_NODES="${EXPECTED_NODES:-${HANGANG_NODES}}"
EXPECTED_TASKS_PER_NODE="${EXPECTED_TASKS_PER_NODE:-${HANGANG_TASKS_PER_NODE}}"
RUN_MODE="${RUN_MODE:-full}"
case "${RUN_MODE}" in
    full|profile|smoke) ;;
    *) echo "[ERROR] RUN_MODE must be full, profile, or smoke." >&2; exit 2 ;;
esac

if [[ "${SLURM_NTASKS:-}" != "${NP}" || "${SLURM_NNODES:-}" != "${EXPECTED_NODES}" ]]; then
    printf '[ERROR] Allocation mismatch: expected tasks=%s nodes=%s; got tasks=%s nodes=%s.\n' \
        "${NP}" "${EXPECTED_NODES}" "${SLURM_NTASKS:-unset}" "${SLURM_NNODES:-unset}" >&2
    exit 3
fi

BIN_DIR="${SUITE_ROOT}/_install/bin"
CUDECOMP_INSTALL="${SUITE_ROOT}/_install/cudecomp"
for executable in cans_profile cans_perf pascal_profile pascal_perf gpu_mpi_preflight; do
    [[ -x "${BIN_DIR}/${executable}" ]] || {
        echo "[ERROR] Missing built executable: ${BIN_DIR}/${executable}" >&2
        exit 4
    }
done
export LD_LIBRARY_PATH="${CUDECOMP_INSTALL}/lib:${LD_LIBRARY_PATH:-}"

CASE_DIR="${RESULT_BASE_OVERRIDE:-${SUITE_ROOT}/results_hangang/${SWEEP_ID}/${PROBLEM}/np${NP}}"
INPUT_DIR="${CASE_DIR}/inputs"
mkdir -p "${INPUT_DIR}"
python3 "${SUITE_ROOT}/tools/generate_case.py" generate \
    --problem "${PROBLEM}" --np "${NP}" --backend "${BACKEND}" \
    --gpus-per-node "${HANGANG_GPUS_PER_NODE}" --out "${INPUT_DIR}" \
    > "${CASE_DIR}/generator.log"
cp "${INPUT_DIR}/case_config.json" "${CASE_DIR}/case_config.json"

local_count_ok="$(python3 -c \
    'import json,sys; print(1 if json.load(open(sys.argv[1], encoding="utf-8"))["local_default_integer_count_ok"] else 0)' \
    "${CASE_DIR}/case_config.json")"
if [[ "${local_count_ok}" != 1 ]]; then
    {
        printf 'status=NOT_FIT\n'
        printf 'reason=LOCAL_DEFAULT_INTEGER_COUNT_LIMIT\n'
        printf 'cans_fit=0\n'
        printf 'pascal_fit=0\n'
    } > "${CASE_DIR}/CASE_NOT_FIT"
    printf '[NOT_FIT] %s NP=%s local element count exceeds INT_MAX.\n' \
        "${PROBLEM}" "${NP}"
    exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CANS_WARMUP="${CANS_WARMUP:-5}"
export CANS_ITERS="${CANS_ITERS:-20}"
export POISSON_CUDECOMP_BACKEND="${BACKEND}"
export POISSON_TDMA_2RHS=1
export POISSON_TDMA_STATIC_OPERATOR=1
export POISSON_WRITE_SOLUTION=0
export POISSON_DEBUG_WARMUP="${POISSON_DEBUG_WARMUP:-${CANS_WARMUP}}"
export POISSON_DEBUG_COLD_PROFILE="${POISSON_DEBUG_COLD_PROFILE:-0}"
export POISSON_WARMUP="${POISSON_WARMUP:-5}"
export POISSON_ITERS="${POISSON_ITERS:-20}"
export POISSON_COARSE_PROFILE="${POISSON_COARSE_PROFILE:-0}"
export COMPARE_PERF_REPEATS="${COMPARE_PERF_REPEATS:-3}"
if [[ "${HANGANG_TOOLCHAIN_MODE}" == cray ]]; then
    export MPICH_GPU_SUPPORT_ENABLED=1
fi

GPU_BIND_ARGS=()
HANGANG_GPU_BIND_MODE_RESOLVED="${HANGANG_GPU_BIND_MODE}"
if [[ "${HANGANG_GPU_BIND_MODE_RESOLVED}" == auto ]]; then
    if srun --help 2>&1 | grep -q -- '--gpu-bind'; then
        HANGANG_GPU_BIND_MODE_RESOLVED=native
    else
        HANGANG_GPU_BIND_MODE_RESOLVED=fallback
    fi
fi
case "${HANGANG_GPU_BIND_MODE_RESOLVED}" in
    native)
        GPU_BIND_ARGS+=(--gpu-bind=closest)
        if srun --help 2>&1 | grep -q -- '--gpus-per-task'; then
            GPU_BIND_ARGS+=(--gpus-per-task=1)
        fi
        ;;
    fallback) ;;
    *) echo '[ERROR] HANGANG_GPU_BIND_MODE must resolve to native or fallback.' >&2; exit 5 ;;
esac
export HANGANG_GPU_BIND_MODE_RESOLVED

SRUN_COMMON=(
    srun
    --nodes="${EXPECTED_NODES}"
    --ntasks="${NP}"
    --ntasks-per-node="${EXPECTED_TASKS_PER_NODE}"
    --cpus-per-task="${HANGANG_CPUS_PER_TASK}"
    --cpu-bind=cores
    "${GPU_BIND_ARGS[@]}"
    --kill-on-bad-exit=1
)

{
    printf 'suite_version=hangang_gh200_v1\n'
    printf 'job_id=%s\n' "${SLURM_JOB_ID}"
    printf 'sweep_id=%s\n' "${SWEEP_ID}"
    printf 'problem=%s\n' "${PROBLEM}"
    printf 'np=%s\n' "${NP}"
    printf 'nodes=%s\n' "${EXPECTED_NODES}"
    printf 'tasks_per_node=%s\n' "${EXPECTED_TASKS_PER_NODE}"
    printf 'node_list=%s\n' "${SLURM_JOB_NODELIST}"
    printf 'backend=%s\n' "${BACKEND}"
    printf 'run_mode=%s\n' "${RUN_MODE}"
    printf 'toolchain=%s\n' "${HANGANG_TOOLCHAIN_MODE}"
    printf 'gpu_arch=cc90\n'
    printf 'gpu_binding=%s\n' "${HANGANG_GPU_BIND_MODE_RESOLVED}"
    printf 'shared_cudecomp=%s\n' "${CUDECOMP_INSTALL}"
    printf 'pascal_np1=1\n'
    printf 'cans_warmup=%s\n' "${CANS_WARMUP}"
    printf 'cans_iters=%s\n' "${CANS_ITERS}"
    printf 'pascal_warmup=%s\n' "${POISSON_WARMUP}"
    printf 'pascal_iters=%s\n' "${POISSON_ITERS}"
    printf 'repeats=%s\n' "${COMPARE_PERF_REPEATS}"
    printf 'managed_memory=FORBIDDEN\n'
} > "${CASE_DIR}/run_config.txt"

{
    uname -a
    printf 'uname_m=%s\n' "$(uname -m)"
    printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES:-scheduler-controlled}"
    printf 'mpich_gpu_support=%s\n' "${MPICH_GPU_SUPPORT_ENABLED:-not-cray}"
    printf 'cuda_version=%s\n' "${CUDA_VERSION}"
    printf 'nvfortran=%s\n' "$(nvfortran --version 2>&1 | head -n 1)"
    if command -v module >/dev/null 2>&1; then module list 2>&1 || true; fi
} > "${CASE_DIR}/environment.txt"
scontrol show hostnames "${SLURM_JOB_NODELIST}" > "${CASE_DIR}/nodes.txt"

topology_args=(srun --nodes="${EXPECTED_NODES}" --ntasks="${EXPECTED_NODES}" --ntasks-per-node=1)
"${topology_args[@]}" bash -c '
    echo "host=$(hostname)"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,compute_cap,memory.total --format=csv,noheader
    nvidia-smi topo -m || true
' > "${CASE_DIR}/topology.txt" 2>&1

"${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
    "${BIN_DIR}/gpu_mpi_preflight" > "${CASE_DIR}/rank_gpu_map.txt" 2>&1
grep -Fq '[PASS] 1 rank / 1 GPU mapping' "${CASE_DIR}/rank_gpu_map.txt"
grep -Fq '[PASS] CUDA-aware MPI device-buffer test' "${CASE_DIR}/rank_gpu_map.txt"

is_not_fit_log()
{
    grep -qiE 'out of memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|cuMemAlloc.*fail|memory allocation.*fail|failed to allocate.*(device|GPU)|oom-kill|COUNT-ERROR.*count limit' "$1"
}

run_step()
{
    local solver="$1" phase="$2" repeat="$3" executable="$4"
    local directory log rc input
    if [[ "${phase}" == profile ]]; then
        directory="${CASE_DIR}/${solver}/profile"
    else
        directory="${CASE_DIR}/${solver}/perf/repeat_${repeat}"
    fi
    mkdir -p "${directory}"
    if [[ "${solver}" == cans ]]; then
        input="${INPUT_DIR}/cans_input.nml"
        cp "${input}" "${directory}/cans_input.nml"
        input="${directory}/cans_input.nml"
    else
        input="${INPUT_DIR}/PARA_INPUT_${NP}.dat"
        cp "${input}" "${directory}/PARA_INPUT_${NP}.dat"
    fi
    log="${directory}/solver.log"
    set +e
    if [[ "${solver}" == cans ]]; then
        (
            cd "${directory}"
            "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                "${executable}" "${input}"
        ) > "${log}" 2>&1
    else
        (
            cd "${directory}"
            "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                "${executable}"
        ) > "${log}" 2>&1
    fi
    rc=$?
    set -e
    printf '%s\n' "${rc}" > "${directory}/exit_code.txt"
    if (( rc == 0 )); then
        printf 'PASS\n' > "${directory}/COMPLETED"
        return 0
    fi
    if is_not_fit_log "${log}"; then
        if grep -qiE 'COUNT-ERROR.*count limit' "${log}"; then
            printf 'NOT_FIT_LOCAL_COUNT_LIMIT\n' > "${directory}/NOT_FIT"
        else
            printf 'NOT_FIT_OOM\n' > "${directory}/NOT_FIT"
        fi
        return 42
    fi
    printf 'solver=%s phase=%s repeat=%s exit_code=%s\n' \
        "${solver}" "${phase}" "${repeat}" "${rc}" > "${CASE_DIR}/failure_reason.txt"
    return "${rc}"
}

cans_fit=1
pascal_fit=1

# Official production timing (RUN_MODE=full) deliberately never executes the
# detailed-profile binaries. Validation smoke/profile modes retain the profile
# phase because they are correctness/diagnostic workflows, not timing sweeps.
if [[ "${RUN_MODE}" != full ]]; then
    if run_step cans profile 0 "${BIN_DIR}/cans_profile"; then
        :
    else
        rc=$?
        if (( rc == 42 )); then cans_fit=0; else exit "${rc}"; fi
    fi
fi
if (( cans_fit == 1 )) && [[ "${RUN_MODE}" != profile ]]; then
    for ((repeat=1; repeat<=COMPARE_PERF_REPEATS; repeat++)); do
        if run_step cans perf "${repeat}" "${BIN_DIR}/cans_perf"; then
            :
        else
            rc=$?
            if (( rc == 42 )); then cans_fit=0; break; else exit "${rc}"; fi
        fi
    done
fi

if [[ "${RUN_MODE}" != full ]]; then
    if run_step pascal profile 0 "${BIN_DIR}/pascal_profile"; then
        :
    else
        rc=$?
        if (( rc == 42 )); then pascal_fit=0; else exit "${rc}"; fi
    fi
fi
if (( pascal_fit == 1 )) && [[ "${RUN_MODE}" != profile ]]; then
    for ((repeat=1; repeat<=COMPARE_PERF_REPEATS; repeat++)); do
        if run_step pascal perf "${repeat}" "${BIN_DIR}/pascal_perf"; then
            :
        else
            rc=$?
            if (( rc == 42 )); then pascal_fit=0; break; else exit "${rc}"; fi
        fi
    done
fi

if (( cans_fit == 0 || pascal_fit == 0 )); then
    {
        printf 'status=NOT_FIT\n'
        printf 'cans_fit=%s\n' "${cans_fit}"
        printf 'pascal_fit=%s\n' "${pascal_fit}"
    } > "${CASE_DIR}/CASE_NOT_FIT"
    printf '[NOT_FIT] %s NP=%s CaNS=%s PaScaL=%s\n' \
        "${PROBLEM}" "${NP}" "${cans_fit}" "${pascal_fit}"
    exit 0
fi

validation_mode=full
[[ "${RUN_MODE}" == profile ]] && validation_mode=profile
[[ "${RUN_MODE}" == full ]] && validation_mode=timing
python3 "${SUITE_ROOT}/tools/validate_case.py" \
    --case-dir "${CASE_DIR}" --mode "${validation_mode}" \
    --repeats "${COMPARE_PERF_REPEATS}" > "${CASE_DIR}/validation.log"

if [[ "${RUN_MODE}" == profile ]]; then
    printf 'PASS\n' > "${CASE_DIR}/PROFILE_COMPLETED"
else
    printf 'PASS\n' > "${CASE_DIR}/CASE_COMPLETED"
fi
printf '[PASS] %s NP=%s backend=%s mode=%s\n' \
    "${PROBLEM}" "${NP}" "${BACKEND}" "${RUN_MODE}"
