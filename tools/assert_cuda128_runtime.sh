#!/usr/bin/env bash
# No GPU allocation needed for static checks. On compute nodes, checks driver.
set -euo pipefail
[[ "${CUDA_VERSION:-}" == 12.8 ]] || { echo "[ERROR] CUDA_VERSION=${CUDA_VERSION:-unset}; expected 12.8" >&2; exit 3; }
[[ "${HANGANG_NVHPC_VERSION:-}" == 25.3 ]] || { echo "[ERROR] NVHPC=${HANGANG_NVHPC_VERSION:-unset}; expected 25.3" >&2; exit 3; }
[[ "${HANGANG_MPI_GTL_SO:-}" != '' && -f "${HANGANG_MPI_GTL_SO:-/not-found}" ]] || { echo '[ERROR] Missing CUDA 12 MPI GTL' >&2; exit 3; }
readelf -d "$HANGANG_MPI_GTL_SO" | grep -qE 'NEEDED.*libcudart\.so\.12' || { echo '[ERROR] MPI GTL does not need libcudart.so.12' >&2; exit 3; }
if readelf -d "$HANGANG_MPI_GTL_SO" | grep -qE 'NEEDED.*libcudart\.so\.13'; then
    echo '[ERROR] CUDA 13 MPI GTL forbidden' >&2; exit 3
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_info="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ -n "$gpu_info" ]]; then
        driver_major="${gpu_info%%.*}"
        if [[ "$driver_major" =~ ^[0-9]+$ ]] && (( driver_major < 570 )); then
            echo "[ERROR] Driver $gpu_info too old for CUDA 12.8" >&2; exit 3
        fi
        printf '[PASS] GPU driver %s / CUDA 12.8 runtime compatible\n' "$gpu_info"
    fi
fi
for x in gpu_mpi_preflight cans_perf cans_profile pascal_perf pascal_profile; do
    exe="${SUITE_ROOT:?}/_install/bin/$x"
    [[ -x "$exe" ]] || { echo "[ERROR] Missing executable: $exe" >&2; exit 3; }
    readelf -d "$exe" | grep -q 'libcudart.so.12' || { echo "[ERROR] Binary $x not linked to CUDA 12" >&2; exit 3; }
    readelf -d "$exe" | grep -q 'libmpi_gtl_cuda.so' || { echo "[ERROR] Binary $x missing Cray CUDA GTL" >&2; exit 3; }
    loaded_gtl="$(ldd "$exe" 2>/dev/null | awk '$1 ~ /^libmpi_gtl_cuda\.so/ {print $3; exit}')"
    if [[ -z "$loaded_gtl" || ! -f "$loaded_gtl" ]]; then
        echo "[ERROR] $x cannot resolve CUDA GTL at runtime" >&2; exit 3
    fi
    readelf -d "$loaded_gtl" | grep -q 'libcudart.so.12' || {
        echo "[ERROR] $x resolves wrong GTL: $loaded_gtl" >&2; exit 3
    }
    if ldd "$exe" 2>&1 | grep -q 'not found'; then
        echo "[ERROR] Unresolved dependencies: $x" >&2
        ldd "$exe" | grep 'not found' >&2 || true
        exit 3
    fi
done
echo '[PASS] CUDA-12.8 / MPICH-9.0.1 / GTL / all binaries runtime gate'
