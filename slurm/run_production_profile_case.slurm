#!/bin/bash
set -euo pipefail

: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${PROFILE_RUN_ID:?PROFILE_RUN_ID is required}"
: "${PROFILE_TOOL:?PROFILE_TOOL is required}"
: "${PROFILE_PROBLEM:?PROFILE_PROBLEM is required}"
: "${PROFILE_NP:?PROFILE_NP is required}"
: "${PROFILE_BACKEND:?PROFILE_BACKEND is required}"

case "${PROFILE_TOOL}" in
    nsys|ncu_basic|ncu_hotspot) ;;
    *) echo "[ERROR] PROFILE_TOOL=${PROFILE_TOOL}" >&2; exit 2 ;;
esac

cd "${SUITE_ROOT}"
# shellcheck disable=SC1091
source "${SUITE_ROOT}/tools/common.sh"
# shellcheck disable=SC1091
source "${SUITE_ROOT}/production_profile_case.conf"
HANGANG_ENV_QUIET=1
export HANGANG_ENV_QUIET
# shellcheck disable=SC1091
source "${SUITE_ROOT}/scripts/load_hangang_env.sh"

NP="${PROFILE_NP}"
compute_resources "${NP}"
EXPECTED_NODES="${EXPECTED_NODES:-${HANGANG_NODES}}"
EXPECTED_TASKS_PER_NODE="${EXPECTED_TASKS_PER_NODE:-${HANGANG_TASKS_PER_NODE}}"
if [[ "${SLURM_NTASKS:-}" != "${NP}" || "${SLURM_NNODES:-}" != "${EXPECTED_NODES}" ]]; then
    printf '[ERROR] Allocation mismatch: expected tasks=%s nodes=%s; got tasks=%s nodes=%s.\n' \
        "${NP}" "${EXPECTED_NODES}" "${SLURM_NTASKS:-unset}" "${SLURM_NNODES:-unset}" >&2
    exit 3
fi

BIN_DIR="${SUITE_ROOT}/_install/bin"
CUDECOMP_INSTALL="${SUITE_ROOT}/_install/cudecomp"
for exe in cans_profile pascal_profile gpu_mpi_preflight; do
    [[ -x "${BIN_DIR}/${exe}" ]] || { echo "[ERROR] missing ${BIN_DIR}/${exe}" >&2; exit 4; }
done
export LD_LIBRARY_PATH="${CUDECOMP_INSTALL}/lib:${LD_LIBRARY_PATH:-}"
if [[ "${PROFILE_TOOL}" == nsys ]]; then
    command -v nsys >/dev/null 2>&1 || { echo '[ERROR] nsys is unavailable.' >&2; exit 5; }
else
    command -v ncu >/dev/null 2>&1 || { echo '[ERROR] ncu is unavailable.' >&2; exit 5; }
fi

CASE_ROOT="${SUITE_ROOT}/profiles_hangang/${PROFILE_RUN_ID}"
CASE_DIR="${CASE_ROOT}/${PROFILE_TOOL}/${PROFILE_PROBLEM}/np${NP}"
INPUT_DIR="${CASE_DIR}/inputs"
mkdir -p "${INPUT_DIR}"
python3 "${SUITE_ROOT}/tools/generate_case.py" generate \
    --problem "${PROFILE_PROBLEM}" --np "${NP}" --backend "${PROFILE_BACKEND}" \
    --gpus-per-node "${HANGANG_GPUS_PER_NODE}" --out "${INPUT_DIR}" \
    > "${CASE_DIR}/generator.log"
cp "${INPUT_DIR}/case_config.json" "${CASE_DIR}/case_config.json"

local_count_ok="$(python3 -c \
    'import json,sys; print(1 if json.load(open(sys.argv[1], encoding="utf-8"))["local_default_integer_count_ok"] else 0)' \
    "${CASE_DIR}/case_config.json")"
if [[ "${local_count_ok}" != 1 ]]; then
    printf 'status=NOT_FIT\nreason=LOCAL_DEFAULT_INTEGER_COUNT_LIMIT\n' > "${CASE_DIR}/PROFILE_NOT_FIT"
    echo "[NOT_FIT] ${PROFILE_PROBLEM} NP=${NP} local element count exceeds INT_MAX."
    exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export POISSON_CUDECOMP_BACKEND="${PROFILE_BACKEND}"
export POISSON_TDMA_2RHS=1
export POISSON_TDMA_STATIC_OPERATOR=1
export POISSON_WRITE_SOLUTION=0
export POISSON_DEBUG_COLD_PROFILE=0
export CANS_WARMUP="${PROFILE_PRE_SOLVES}"
export CANS_ITERS=1
export POISSON_DEBUG_WARMUP="${PROFILE_PRE_SOLVES}"
export POISSON_WARMUP="${PROFILE_PRE_SOLVES}"
export POISSON_ITERS=1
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
    *) echo '[ERROR] HANGANG_GPU_BIND_MODE must resolve to native or fallback.' >&2; exit 6 ;;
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
    printf 'profile_run_id=%s\n' "${PROFILE_RUN_ID}"
    printf 'tool=%s\n' "${PROFILE_TOOL}"
    printf 'problem=%s\n' "${PROFILE_PROBLEM}"
    printf 'np=%s\n' "${NP}"
    printf 'nodes=%s\n' "${EXPECTED_NODES}"
    printf 'tasks_per_node=%s\n' "${EXPECTED_TASKS_PER_NODE}"
    printf 'backend=%s\n' "${PROFILE_BACKEND}"
    printf 'gpu_binding=%s\n' "${HANGANG_GPU_BIND_MODE_RESOLVED}"
    printf 'profile_pre_solves=%s\n' "${PROFILE_PRE_SOLVES}"
    printf 'captured_solve_index=%s\n' "$((PROFILE_PRE_SOLVES + 1))"
    printf 'captured_solve_count=1\n'
    printf 'ncu_profile_rank=%s\n' "${PROFILE_RANK}"
    printf 'managed_memory=FORBIDDEN\n'
} > "${CASE_DIR}/run_config.txt"

scontrol show hostnames "${SLURM_JOB_NODELIST}" > "${CASE_DIR}/nodes.txt"
"${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
    "${BIN_DIR}/gpu_mpi_preflight" > "${CASE_DIR}/rank_gpu_map.txt" 2>&1
grep -Fq '[PASS] 1 rank / 1 GPU mapping' "${CASE_DIR}/rank_gpu_map.txt"
grep -Fq '[PASS] CUDA-aware MPI device-buffer test' "${CASE_DIR}/rank_gpu_map.txt"

is_not_fit_log()
{
    grep -qiE 'out of memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|cuMemAlloc.*fail|memory allocation.*fail|failed to allocate.*(device|GPU)|oom-kill|COUNT-ERROR.*count limit' "$1"
}

run_solver()
{
    local solver="$1" exe="$2"
    local work="${CASE_DIR}/${solver}" input_arg="" cli_log rc report_count
    mkdir -p "${work}"
    if [[ "${solver}" == cans ]]; then
        cp "${INPUT_DIR}/cans_input.nml" "${work}/cans_input.nml"
        input_arg="cans_input.nml"
    else
        cp "${INPUT_DIR}/PARA_INPUT_${NP}.dat" "${work}/PARA_INPUT_${NP}.dat"
    fi
    cli_log="${work}/profiler_cli.log"

    set +e
    if [[ "${PROFILE_TOOL}" == nsys ]]; then
        local report_prefix="${work}/${solver}_nsys_rank%q{SLURM_PROCID}"
        local -a profiler=(
            nsys profile
            --trace=cuda,nvtx,osrt
            --sample=none
            --cpuctxsw=none
            --cuda-event-trace=false
            --capture-range=cudaProfilerApi
            --capture-range-end=stop
            --flush-on-cudaprofilerstop=true
            --force-overwrite=true
            --output="${report_prefix}"
        )
        if [[ "${solver}" == cans ]]; then
            (
                cd "${work}"
                "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                    "${profiler[@]}" "${exe}" "${input_arg}"
            ) > "${cli_log}" 2>&1
        else
            (
                cd "${work}"
                "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                    "${profiler[@]}" "${exe}"
            ) > "${cli_log}" 2>&1
        fi
    else
        export PROFILE_TOOL PROFILE_RANK SUITE_ROOT NCU_HOTSPOT_KERNEL_REGEX NCU_HOTSPOT_LAUNCH_COUNT
        export NCU_REPORT_PREFIX="${work}/${solver}_${PROFILE_TOOL}"
        if [[ "${solver}" == cans ]]; then
            (
                cd "${work}"
                "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                    "${SUITE_ROOT}/tools/ncu_rank_select_wrapper.sh" "${exe}" "${input_arg}"
            ) > "${cli_log}" 2>&1
        else
            (
                cd "${work}"
                "${SRUN_COMMON[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" \
                    "${SUITE_ROOT}/tools/ncu_rank_select_wrapper.sh" "${exe}"
            ) > "${cli_log}" 2>&1
        fi
    fi
    rc=$?
    set -e
    printf '%s\n' "${rc}" > "${work}/exit_code.txt"
    if (( rc != 0 )); then
        if is_not_fit_log "${cli_log}"; then
            printf 'NOT_FIT_OOM\n' > "${work}/NOT_FIT"
            return 42
        fi
        echo "[ERROR] ${PROFILE_TOOL}/${solver} failed with rc=${rc}; tail follows" >&2
        tail -120 "${cli_log}" >&2 || true
        return "${rc}"
    fi

    if [[ "${PROFILE_TOOL}" == nsys ]]; then
        report_count="$(find "${work}" -maxdepth 1 -type f -name "${solver}_nsys_rank*.nsys-rep" | wc -l)"
        if [[ "${report_count}" != "${NP}" ]]; then
            echo "[ERROR] expected ${NP} NSYS reports for ${solver}, found ${report_count}" >&2
            return 20
        fi
        local rank0_report="${work}/${solver}_nsys_rank0.nsys-rep"
        if [[ -f "${rank0_report}" ]]; then
            nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "${rank0_report}" \
                > "${work}/nsys_rank0_stats.txt" 2>&1 || true
        fi
        printf '[REPORTS] %s NSYS reports under %s\n' "${report_count}" "${work}"
    else
        local report="${work}/${solver}_${PROFILE_TOOL}_rank${PROFILE_RANK}.ncu-rep"
        [[ -f "${report}" ]] || {
            echo "[ERROR] missing NCU report for selected rank ${PROFILE_RANK}: ${report}" >&2
            return 21
        }
        printf '[REPORT] %s\n' "${report}"
    fi

    if [[ "${solver}" == cans ]]; then
        grep -Fq '[CANS-CORRECTNESS] RMS error against analytic solution:' "${cli_log}"
    else
        grep -Fq 'RMS error against analytic solution:' "${cli_log}"
    fi
    printf 'PASS\n' > "${work}/COMPLETED"
}

cans_fit=1
pascal_fit=1
if run_solver cans "${BIN_DIR}/cans_profile"; then :; else rc=$?; (( rc == 42 )) && cans_fit=0 || exit "${rc}"; fi
if run_solver pascal "${BIN_DIR}/pascal_profile"; then :; else rc=$?; (( rc == 42 )) && pascal_fit=0 || exit "${rc}"; fi

if (( cans_fit == 0 || pascal_fit == 0 )); then
    {
        printf 'status=NOT_FIT\n'
        printf 'cans_fit=%s\n' "${cans_fit}"
        printf 'pascal_fit=%s\n' "${pascal_fit}"
    } > "${CASE_DIR}/PROFILE_NOT_FIT"
    printf '[NOT_FIT] %s NP=%s CaNS=%s PaScaL=%s\n' \
        "${PROFILE_PROBLEM}" "${NP}" "${cans_fit}" "${pascal_fit}"
    exit 0
fi

printf 'PASS\ntool=%s\nproblem=%s\nnp=%s\nbackend=%s\nprofile_pre_solves=%s\ncaptured_solve=1\n' \
    "${PROFILE_TOOL}" "${PROFILE_PROBLEM}" "${NP}" "${PROFILE_BACKEND}" "${PROFILE_PRE_SOLVES}" \
    > "${CASE_DIR}/PROFILE_COMPLETED"
printf '[PASS] production profile tool=%s problem=%s NP=%s backend=%s\n' \
    "${PROFILE_TOOL}" "${PROFILE_PROBLEM}" "${NP}" "${PROFILE_BACKEND}"
printf '[RESULT] %s\n' "${CASE_DIR}"
