#!/bin/bash
# Usage: source ./scripts/00_reset_hangang_shell.sh
# Resets project/toolchain exports in the CURRENT shell without corrupting
# Lmod's own LOADEDMODULES/MODULEPATH bookkeeping.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "[ERROR] Source this script: source ./scripts/00_reset_hangang_shell.sh" >&2
    exit 2
fi

export LOADEDMODULES="${LOADEDMODULES:-}"
export _LMFILES_="${_LMFILES_:-}"
module purge 2>/dev/null || true
# Some Hangang/Lmod configurations unset these when the module set is empty.
export LOADEDMODULES="${LOADEDMODULES:-}"
export _LMFILES_="${_LMFILES_:-}"

for v in $(compgen -v | grep '^HANGANG_' || true); do
    unset "$v"
done

unset SUITE_ROOT MAX_ACTIVE_JOBS MAX_ACTIVE_GPUS STOP_ON_FAILURE POLL_SECONDS \
      CANS_WARMUP CANS_ITERS POISSON_WARMUP POISSON_ITERS \
      COMPARE_PERF_REPEATS SWEEP_ID BACKEND RUN_MODE \
      EXPECTED_NODES EXPECTED_TASKS_PER_NODE \
      CUDA_HOME CUDA_PATH CUDA_VERSION CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES \
      NVHPC_CUDA_HOME NVCOMPILER_CUDA_HOME NVHPC_COMPILER_ROOT NVHPC_SDK_ROOT \
      CUDECOMP_NCCL_HOME CUDECOMP_NVSHMEM_HOME NCCL_HOME CRAY_NCCL_PREFIX \
      CC CXX FC F77 F90 MPICC MPICXX MPIFC MPIFORT \
      CFLAGS CXXFLAGS FFLAGS FCFLAGS NVFORTRANFLAGS LDFLAGS

_clean_hangang_colon_path() {
    local value="$1" out="" item
    IFS=':' read -ra _parts <<< "$value"
    for item in "${_parts[@]}"; do
        [[ -z "$item" ]] && continue
        case "$item" in
            /apps/NVIDIA/hpc_sdk/Linux_aarch64/25.3/cuda/12.8/bin|\
            /apps/NVIDIA/hpc_sdk/Linux_aarch64/25.3/cuda/12.8/lib64|\
            /apps/NVIDIA/hpc_sdk/Linux_aarch64/25.3/cuda/12.8/lib|\
            /apps/NVIDIA/hpc_sdk/Linux_aarch64/25.3/comm_libs/12.8/nccl/lib|\
            /apps/NVIDIA/hpc_sdk/Linux_aarch64/25.3/comm_libs/12.8/nccl/lib64) continue ;;
        esac
        out="${out:+${out}:}${item}"
    done
    printf '%s' "$out"
}

PATH="$(_clean_hangang_colon_path "$PATH")"
LD_LIBRARY_PATH="$(_clean_hangang_colon_path "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH
unset -f _clean_hangang_colon_path
hash -r

echo "[PASS] Hangang project/toolchain shell state reset."
module list 2>&1 || true
env | grep -E '^(HANGANG_|CUDA_|NVHPC_|NVCOMPILER_|CUDECOMP_|NCCL_|SUITE_ROOT=)' \
    || echo "[CLEAN] no project CUDA/Hangang exports"
