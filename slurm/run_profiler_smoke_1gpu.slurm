#!/bin/bash
set -euo pipefail

: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${SMOKE_ID:?SMOKE_ID is required}"
: "${PROFILE_TOOL:?PROFILE_TOOL is required: nsys, ncu_basic, or ncu_hotspot}"
PROBLEM="${PROFILE_SMOKE_PROBLEM:-weak256}"
BACKEND="${BACKEND:-mpi_a2a}"
NP=1

case "${PROFILE_TOOL}" in
    nsys|ncu_basic|ncu_hotspot) ;;
    *) echo "[ERROR] PROFILE_TOOL=${PROFILE_TOOL}" >&2; exit 2 ;;
esac

cd "${SUITE_ROOT}"
source "${SUITE_ROOT}/tools/common.sh"
HANGANG_ENV_QUIET=1
export HANGANG_ENV_QUIET
source "${SUITE_ROOT}/scripts/load_hangang_env.sh"

compute_resources 1
[[ "${SLURM_NTASKS:-}" == 1 && "${SLURM_NNODES:-}" == 1 ]] || {
    echo "[ERROR] profiler smoke requires exactly 1 task / 1 node" >&2
    exit 3
}

BIN_DIR="${SUITE_ROOT}/_install/bin"
CUDECOMP_INSTALL="${SUITE_ROOT}/_install/cudecomp"
export LD_LIBRARY_PATH="${CUDECOMP_INSTALL}/lib:${LD_LIBRARY_PATH:-}"
for exe in cans_profile pascal_profile gpu_mpi_preflight; do
    [[ -x "${BIN_DIR}/${exe}" ]] || { echo "[ERROR] missing ${BIN_DIR}/${exe}" >&2; exit 4; }
done
if [[ "${PROFILE_TOOL}" == nsys ]]; then
    command -v nsys >/dev/null 2>&1 || { echo '[ERROR] nsys is unavailable in the Hangang NVIDIA environment.' >&2; exit 5; }
    nsys --version | tee "${SUITE_ROOT}/nsys_version_last.txt"
else
    command -v ncu >/dev/null 2>&1 || { echo '[ERROR] ncu is unavailable in the Hangang NVIDIA environment.' >&2; exit 5; }
    ncu --version | tee "${SUITE_ROOT}/ncu_version_last.txt"
fi

CASE_DIR="${SUITE_ROOT}/profiler_smoke_hangang/${SMOKE_ID}/${PROFILE_TOOL}"
INPUT_DIR="${CASE_DIR}/inputs"
mkdir -p "${INPUT_DIR}"
python3 "${SUITE_ROOT}/tools/generate_case.py" generate \
    --problem "${PROBLEM}" --np 1 --backend "${BACKEND}" \
    --gpus-per-node "${HANGANG_GPUS_PER_NODE}" --out "${INPUT_DIR}" \
    > "${CASE_DIR}/generator.log"
cp "${INPUT_DIR}/case_config.json" "${CASE_DIR}/case_config.json"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MPICH_GPU_SUPPORT_ENABLED=1
export CANS_WARMUP=1 CANS_ITERS=1
export POISSON_DEBUG_WARMUP=1 POISSON_DEBUG_COLD_PROFILE=0
export POISSON_CUDECOMP_BACKEND="${BACKEND}"
export POISSON_TDMA_2RHS=1 POISSON_TDMA_STATIC_OPERATOR=1 POISSON_WRITE_SOLUTION=0

GPU_BIND_ARGS=()
HANGANG_GPU_BIND_MODE_RESOLVED="${HANGANG_GPU_BIND_MODE}"
if [[ "${HANGANG_GPU_BIND_MODE_RESOLVED}" == auto ]]; then
    if srun --help 2>&1 | grep -q -- '--gpu-bind'; then HANGANG_GPU_BIND_MODE_RESOLVED=native; else HANGANG_GPU_BIND_MODE_RESOLVED=fallback; fi
fi
if [[ "${HANGANG_GPU_BIND_MODE_RESOLVED}" == native ]]; then
    GPU_BIND_ARGS+=(--gpu-bind=closest)
    if srun --help 2>&1 | grep -q -- '--gpus-per-task'; then GPU_BIND_ARGS+=(--gpus-per-task=1); fi
fi
export HANGANG_GPU_BIND_MODE_RESOLVED
SRUN=(srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${HANGANG_CPUS_PER_TASK}" --cpu-bind=cores "${GPU_BIND_ARGS[@]}" --kill-on-bad-exit=1)

"${SRUN[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" "${BIN_DIR}/gpu_mpi_preflight" > "${CASE_DIR}/preflight.log" 2>&1
grep -Fq '[PASS] 1 rank / 1 GPU mapping' "${CASE_DIR}/preflight.log"
grep -Fq '[PASS] CUDA-aware MPI device-buffer test' "${CASE_DIR}/preflight.log"

run_solver()
{
    local solver="$1" exe="$2" work="$3" input_arg=""
    mkdir -p "${work}"
    if [[ "${solver}" == cans ]]; then
        cp "${INPUT_DIR}/cans_input.nml" "${work}/cans_input.nml"
        input_arg="cans_input.nml"
    else
        cp "${INPUT_DIR}/PARA_INPUT_1.dat" "${work}/PARA_INPUT_1.dat"
    fi

    local prefix="${work}/${solver}_${PROFILE_TOOL}"
    local cli_log="${work}/profiler_cli.log"
    local -a profiler
    if [[ "${PROFILE_TOOL}" == nsys ]]; then
        profiler=(
            nsys profile
            --trace=cuda,nvtx,osrt
            --sample=none
            --cpuctxsw=none
            --cuda-event-trace=false
            --capture-range=cudaProfilerApi
            --capture-range-end=stop
            --flush-on-cudaprofilerstop=true
            --force-overwrite=true
            --output="${prefix}"
        )
    elif [[ "${PROFILE_TOOL}" == ncu_basic ]]; then
        profiler=(
            ncu
            --profile-from-start off
            --set basic
            --target-processes all
            --import-source yes
            --source-folders "${SUITE_ROOT}"
            --force-overwrite
            --export "${prefix}"
        )
    else
        profiler=(
            ncu
            --profile-from-start off
            --section SpeedOfLight
            --section MemoryWorkloadAnalysis
            --section Occupancy
            --section SourceCounters
            --kernel-name-base function
            --kernel-name 'regex:.*(transpose|Transpose|tdma|TDMA|gaussel|Poisson|poisson|pack|unpack).*'
            --launch-count "${NCU_HOTSPOT_LAUNCH_COUNT:-12}"
            --target-processes all
            --import-source yes
            --source-folders "${SUITE_ROOT}"
            --force-overwrite
            --export "${prefix}"
        )
    fi

    set +e
    if [[ "${solver}" == cans ]]; then
        (
            cd "${work}"
            "${SRUN[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" "${profiler[@]}" "${exe}" "${input_arg}"
        ) > "${cli_log}" 2>&1
    else
        (
            cd "${work}"
            "${SRUN[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" "${profiler[@]}" "${exe}"
        ) > "${cli_log}" 2>&1
    fi
    local rc=$?
    set -e
    printf '%s\n' "${rc}" > "${work}/exit_code.txt"
    if (( rc != 0 )); then
        echo "[ERROR] ${PROFILE_TOOL}/${solver} failed with rc=${rc}; tail follows" >&2
        tail -80 "${cli_log}" >&2 || true
        return "${rc}"
    fi

    if [[ "${PROFILE_TOOL}" == nsys ]]; then
        report="${prefix}.nsys-rep"
        [[ -f "${report}" ]] || { echo "[ERROR] missing Nsight Systems report: ${report}" >&2; return 20; }
        nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "${report}" > "${work}/nsys_stats.txt" 2>&1 || true
        echo "[REPORT] ${report}"
    else
        report="${prefix}.ncu-rep"
        [[ -f "${report}" ]] || { echo "[ERROR] missing Nsight Compute report: ${report}" >&2; return 21; }
        echo "[REPORT] ${report}"
    fi
}

run_solver cans "${BIN_DIR}/cans_profile" "${CASE_DIR}/cans"
run_solver pascal "${BIN_DIR}/pascal_profile" "${CASE_DIR}/pascal"

printf 'PASS\nproblem=%s\nnp=1\nbackend=%s\ntool=%s\nprofile_scope=one_warmed_solve_via_cudaProfilerStartStop\n' \
    "${PROBLEM}" "${BACKEND}" "${PROFILE_TOOL}" > "${CASE_DIR}/PROFILE_SMOKE_PASS"
echo "[PASS] ${PROFILE_TOOL} smoke: ${PROBLEM} NP=1 backend=${BACKEND}"
echo "[RESULT] ${CASE_DIR}"
