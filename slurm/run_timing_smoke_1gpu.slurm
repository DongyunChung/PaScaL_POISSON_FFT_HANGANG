#!/bin/bash
set -euo pipefail

: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${SMOKE_ID:?SMOKE_ID is required}"
PROBLEM="${PROFILE_SMOKE_PROBLEM:-weak256}"
BACKEND="${BACKEND:-mpi_a2a}"
NP=1

cd "${SUITE_ROOT}"
source "${SUITE_ROOT}/tools/common.sh"
HANGANG_ENV_QUIET=1
export HANGANG_ENV_QUIET
source "${SUITE_ROOT}/scripts/load_hangang_env.sh"

compute_resources 1
[[ "${SLURM_NTASKS:-}" == 1 && "${SLURM_NNODES:-}" == 1 ]] || {
    echo "[ERROR] timing smoke requires exactly 1 task / 1 node" >&2
    exit 3
}

BIN_DIR="${SUITE_ROOT}/_install/bin"
CUDECOMP_INSTALL="${SUITE_ROOT}/_install/cudecomp"
export LD_LIBRARY_PATH="${CUDECOMP_INSTALL}/lib:${LD_LIBRARY_PATH:-}"
for exe in cans_perf pascal_perf gpu_mpi_preflight; do
    [[ -x "${BIN_DIR}/${exe}" ]] || { echo "[ERROR] missing ${BIN_DIR}/${exe}" >&2; exit 4; }
done

CASE_DIR="${SUITE_ROOT}/profiler_smoke_hangang/${SMOKE_ID}/01_timing"
INPUT_DIR="${CASE_DIR}/inputs"
mkdir -p "${INPUT_DIR}"
python3 "${SUITE_ROOT}/tools/generate_case.py" generate \
    --problem "${PROBLEM}" --np 1 --backend "${BACKEND}" \
    --gpus-per-node "${HANGANG_GPUS_PER_NODE}" --out "${INPUT_DIR}" \
    > "${CASE_DIR}/generator.log"
cp "${INPUT_DIR}/case_config.json" "${CASE_DIR}/case_config.json"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MPICH_GPU_SUPPORT_ENABLED=1
export CANS_WARMUP=1 CANS_ITERS=2
export POISSON_WARMUP=1 POISSON_ITERS=2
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

mkdir -p "${CASE_DIR}/cans" "${CASE_DIR}/pascal"
cp "${INPUT_DIR}/cans_input.nml" "${CASE_DIR}/cans/cans_input.nml"
cp "${INPUT_DIR}/PARA_INPUT_1.dat" "${CASE_DIR}/pascal/PARA_INPUT_1.dat"
(
    cd "${CASE_DIR}/cans"
    "${SRUN[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" "${BIN_DIR}/cans_perf" cans_input.nml
) > "${CASE_DIR}/cans/solver.log" 2>&1
(
    cd "${CASE_DIR}/pascal"
    "${SRUN[@]}" "${SUITE_ROOT}/tools/rank_wrapper.sh" "${BIN_DIR}/pascal_perf"
) > "${CASE_DIR}/pascal/solver.log" 2>&1

grep -F '[CANS-PERF] Steady-state average' "${CASE_DIR}/cans/solver.log" | tail -1 | tee "${CASE_DIR}/cans/timing.txt"
grep -F '[PERF] Steady-state average' "${CASE_DIR}/pascal/solver.log" | tail -1 | tee "${CASE_DIR}/pascal/timing.txt"
grep -Fq '[CANS-CORRECTNESS] RMS error against analytic solution:' "${CASE_DIR}/cans/solver.log"
grep -Fq 'RMS error against analytic solution:' "${CASE_DIR}/pascal/solver.log"

printf 'PASS\nproblem=%s\nnp=1\nbackend=%s\nwarmup=1\ntimed=2\n' "${PROBLEM}" "${BACKEND}" > "${CASE_DIR}/TIMING_SMOKE_PASS"
echo "[PASS] timing smoke: ${PROBLEM} NP=1 backend=${BACKEND}"
echo "[RESULT] ${CASE_DIR}"
