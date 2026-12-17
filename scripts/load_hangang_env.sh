#!/bin/bash

# Source this file before building or running on Hangang. Exact site module
# names can be supplied with HANGANG_MODULES; otherwise a conservative
# PrgEnv-nvidia/site-NVHPC discovery path is used.

LOAD_HANGANG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${LOAD_HANGANG_ROOT}/tools/common.sh"

hangang_env_fail()
{
    printf '[ERROR] %s\n' "$*" >&2
    return 1 2>/dev/null || exit 1
}

repair_lmod_state()
{
    # Hangang's Cray PrgEnv modulefile directly reads env(LOADEDMODULES).
    # Lmod may unset LOADEDMODULES/_LMFILES_ after `module purge` when the
    # loaded-module set becomes empty.  Re-create the empty bookkeeping
    # variables before any subsequent module load.
    export LOADEDMODULES="${LOADEDMODULES:-}"
    export _LMFILES_="${_LMFILES_:-}"
}

initialize_modules()
{
    if command -v module >/dev/null 2>&1; then
        repair_lmod_state
        return 0
    fi
    local init
    for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
        if [[ -r "${init}" ]]; then
            # shellcheck disable=SC1090
            source "${init}"
            if command -v module >/dev/null 2>&1; then
                repair_lmod_state
                return 0
            fi
        fi
    done
    return 1
}

module_try_load()
{
    local name="$1"
    module load "${name}" >/dev/null 2>&1
}

hangang_toolchain_ready()
{
    command -v nvfortran >/dev/null 2>&1 \
        && command -v nvc++ >/dev/null 2>&1 \
        && command -v nvcc >/dev/null 2>&1 \
        && command -v ftn >/dev/null 2>&1 \
        && command -v CC >/dev/null 2>&1 \
        && command -v cc >/dev/null 2>&1
}

autoload_hangang_modules()
{
    initialize_modules || return 0

    # A Slurm child shell can inherit the already-loaded Cray/NVIDIA
    # environment. Do not purge/reload it: on Hangang that can break the
    # Cray modulefile state (LOADEDMODULES) during nested execution.
    if hangang_toolchain_ready; then
        return 0
    fi

    if [[ -n "${HANGANG_MODULES}" ]]; then
        if [[ "${HANGANG_MODULE_PURGE:-1}" == 1 ]]; then
            repair_lmod_state
            module purge >/dev/null 2>&1 || true
            repair_lmod_state
        fi
        local item
        for item in ${HANGANG_MODULES}; do
            module load "${item}" || return 1
        done
        hash -r
        return 0
    fi

    if [[ "${HANGANG_MODULE_PURGE:-1}" == 1 ]]; then
        repair_lmod_state
        module purge >/dev/null 2>&1 || true
        repair_lmod_state
    fi
    module_try_load PrgEnv-nvidia || true
    module_try_load cray-mpich || true
    module_try_load craype-accel-nvidia90 || true
    if ! command -v nvfortran >/dev/null 2>&1; then
        local compiler_module
        for compiler_module in nvhpc NVHPC nvidia-hpc-sdk; do
            module_try_load "${compiler_module}" && break
        done
    fi
    if ! command -v nvcc >/dev/null 2>&1; then
        local cuda_module
        for cuda_module in cudatoolkit cuda cpe-cuda; do
            module_try_load "${cuda_module}" && break
        done
    fi
    hash -r
}

autoload_hangang_modules || hangang_env_fail \
    "Failed to load HANGANG_MODULES='${HANGANG_MODULES}'. Check 01_probe_hangang output."

if ! command -v nvfortran >/dev/null 2>&1 \
   || ! command -v nvc++ >/dev/null 2>&1; then
    hangang_env_fail "NVHPC nvfortran/nvc++ are required; set exact HANGANG_MODULES."
fi
if ! command -v nvcc >/dev/null 2>&1 && [[ -z "${HANGANG_CUDA_HOME:-}" ]]; then
    hangang_env_fail "CUDA nvcc is unavailable; set HANGANG_MODULES or HANGANG_CUDA_HOME."
fi

case "${HANGANG_TOOLCHAIN}" in
    auto)
        if command -v ftn >/dev/null 2>&1 \
           && command -v CC >/dev/null 2>&1 \
           && command -v cc >/dev/null 2>&1 \
           && command -v nvfortran >/dev/null 2>&1; then
            HANGANG_TOOLCHAIN_MODE=cray
        elif command -v mpifort >/dev/null 2>&1 \
             && command -v mpicxx >/dev/null 2>&1; then
            HANGANG_TOOLCHAIN_MODE=nvhpc
        else
            hangang_env_fail "No supported Cray or site-NVHPC MPI wrapper set was detected."
        fi
        ;;
    cray)
        HANGANG_TOOLCHAIN_MODE=cray
        ;;
    nvhpc)
        HANGANG_TOOLCHAIN_MODE=nvhpc
        ;;
    *)
        hangang_env_fail "HANGANG_TOOLCHAIN must be auto, cray, or nvhpc."
        ;;
esac

if [[ "${HANGANG_TOOLCHAIN_MODE}" == cray ]]; then
    for required in ftn CC cc; do
        command -v "${required}" >/dev/null 2>&1 \
            || hangang_env_fail "Cray mode requires ${required}."
    done
    HANGANG_FC="$(command -v ftn)"
    HANGANG_CXX="$(command -v CC)"
    HANGANG_CC="$(command -v cc)"
    HANGANG_MPI_FC="${HANGANG_FC}"
    HANGANG_MPI_CXX="${HANGANG_CXX}"
else
    HANGANG_FC="$(command -v mpifort 2>/dev/null || command -v mpif90 2>/dev/null || true)"
    HANGANG_CXX="$(command -v mpicxx 2>/dev/null || command -v mpiCC 2>/dev/null || true)"
    HANGANG_CC="$(command -v mpicc 2>/dev/null || true)"
    [[ -n "${HANGANG_FC}" && -n "${HANGANG_CXX}" ]] \
        || hangang_env_fail "Site-NVHPC mode requires MPI Fortran and C++ wrappers."
    HANGANG_MPI_FC="${HANGANG_FC}"
    HANGANG_MPI_CXX="${HANGANG_CXX}"
fi

if [[ -n "${HANGANG_CUDA_HOME:-}" ]]; then
    CUDA_HOME="$(cd "${HANGANG_CUDA_HOME}" && pwd)"
else
    CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
fi
[[ -x "${CUDA_HOME}/bin/nvcc" ]] \
    || hangang_env_fail "CUDA toolkit is incomplete at ${CUDA_HOME}."
CUDA_PATH="${CUDA_HOME}"
NVHPC_CUDA_HOME="${CUDA_HOME}"
NVCOMPILER_CUDA_HOME="${CUDA_HOME}"
CUDA_VERSION="$("${CUDA_HOME}/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
[[ -n "${CUDA_VERSION}" ]] || hangang_env_fail "Could not determine CUDA version."

HANGANG_GPU_FLAGS="${HANGANG_GPU_FLAGS:--gpu=cc90}"
official_flag_text="${HANGANG_GPU_FLAGS} ${HANGANG_CPU_ARCH_FLAGS:-} ${NVFORTRANFLAGS:-} ${FFLAGS:-}"
if [[ "${official_flag_text}" == *managed* || "${official_flag_text}" == *unified* ]]; then
    hangang_env_fail "Managed/unified-memory GPU flags are forbidden for official runs."
fi

select_cuda_host_cxx()
{
    local candidate version major
    for candidate in "${HANGANG_CUDA_HOST_CXX:-}" "$(command -v g++ 2>/dev/null || true)" "$(command -v c++ 2>/dev/null || true)"; do
        [[ -n "${candidate}" && -x "${candidate}" ]] || continue
        version="$("${candidate}" -dumpfullversion -dumpversion 2>/dev/null | head -n 1)"
        major="${version%%.*}"
        [[ "${major}" =~ ^[0-9]+$ ]] || continue
        if (( major >= 7 && major <= 15 )); then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

HANGANG_CUDA_HOST_CXX="$(select_cuda_host_cxx)" \
    || hangang_env_fail "No CUDA-compatible host C++ compiler was found."

cmake_supported()
{
    local executable="$1" version major minor rest
    version="$("${executable}" --version 2>/dev/null | sed -n '1s/.*version[[:space:]]\+\([0-9][0-9.]*\).*/\1/p')"
    major="${version%%.*}"
    rest="${version#*.}"
    minor="${rest%%.*}"
    [[ "${major}" =~ ^[0-9]+$ && "${minor}" =~ ^[0-9]+$ ]] || return 1
    (( major > 3 || (major == 3 && minor >= 20) ))
}

HANGANG_CMAKE_BIN="${HANGANG_CMAKE:-$(command -v cmake 2>/dev/null || true)}"
if [[ -z "${HANGANG_CMAKE_BIN}" || ! -x "${HANGANG_CMAKE_BIN}" ]] \
   || ! cmake_supported "${HANGANG_CMAKE_BIN}"; then
    if initialize_modules; then
        module load cmake >/dev/null 2>&1 || true
        hash -r
        HANGANG_CMAKE_BIN="$(command -v cmake 2>/dev/null || true)"
    fi
fi
[[ -n "${HANGANG_CMAKE_BIN}" && -x "${HANGANG_CMAKE_BIN}" ]] \
    && cmake_supported "${HANGANG_CMAKE_BIN}" \
    || hangang_env_fail "CMake >= 3.20 is required by the bundled 2DECOMP source."

NVHPC_COMPILER_ROOT="$(cd "$(dirname "$(command -v nvfortran)")/.." && pwd)"
NVHPC_SDK_ROOT="${NVHPC_COMPILER_ROOT%/compilers}"

select_nccl_home()
{
    local candidate discovered
    for candidate in \
        "${HANGANG_NCCL_HOME:-}" \
        "${NCCL_HOME:-}" \
        "${CRAY_NCCL_PREFIX:-}" \
        "${NVHPC_SDK_ROOT}/comm_libs/${CUDA_VERSION}/nccl" \
        "${NVHPC_SDK_ROOT}/comm_libs/nccl"; do
        [[ -n "${candidate}" && -f "${candidate}/include/nccl.h" ]] || continue
        if [[ -f "${candidate}/lib/libnccl.so" || -f "${candidate}/lib64/libnccl.so" ]]; then
            cd "${candidate}" && pwd
            return 0
        fi
    done
    discovered="$(find "${NVHPC_SDK_ROOT}/comm_libs" -type f -path '*/include/nccl.h' -print -quit 2>/dev/null || true)"
    if [[ -n "${discovered}" ]]; then
        cd "$(dirname "${discovered}")/.." && pwd
        return 0
    fi
    return 1
}

CUDECOMP_NCCL_HOME="$(select_nccl_home || true)"
CUDECOMP_NVSHMEM_HOME="${HANGANG_NVSHMEM_HOME:-}"

select_libfabric_home()
{
    local candidate hit
    for candidate in \
        "${HANGANG_LIBFABRIC_HOME:-}" \
        "${CRAY_LIBFABRIC_PREFIX:-}" \
        /opt/cray/libfabric/*; do
        [[ -n "${candidate}" && -d "${candidate}" ]] || continue
        if [[ -f "${candidate}/lib64/libfabric.so.1" || -f "${candidate}/lib/libfabric.so.1" ]]; then
            cd "${candidate}" && pwd
            return 0
        fi
    done
    hit="$(find /opt/cray/libfabric -maxdepth 3 -type f -name 'libfabric.so.1' -print -quit 2>/dev/null || true)"
    [[ -n "${hit}" ]] || return 1
    cd "$(dirname "${hit}")/.." && pwd
}

select_cray_mpi_include()
{
    local candidate=""
    local root=""

    for candidate in \
        "${HANGANG_CRAY_MPI_INCLUDE:-}" \
        "${CRAY_MPICH_DIR:+${CRAY_MPICH_DIR}/include}" \
        "${CRAY_MPICH_PREFIX:+${CRAY_MPICH_PREFIX}/include}" \
        "/opt/cray/pe/mpich/9.0.1/ofi/nvidia/23.3/include"; do
        [[ -n "${candidate}" && -f "${candidate}/mpi.h" ]] || continue
        printf '%s' "${candidate}"
        return 0
    done

    # Fallback for a minor site module revision while preserving the Hangang
    # OFI/NVIDIA MPICH variant required by nvcc CUDA sources.
    for root in /opt/cray/pe/mpich/*/ofi/nvidia/*/include; do
        [[ -f "${root}/mpi.h" ]] || continue
        printf '%s' "${root}"
        return 0
    done
    return 1
}

HANGANG_CRAY_MPI_INCLUDE="$(select_cray_mpi_include || true)"
[[ -n "${HANGANG_CRAY_MPI_INCLUDE}" && -f "${HANGANG_CRAY_MPI_INCLUDE}/mpi.h" ]] \
    || hangang_env_fail "Cray MPICH mpi.h for nvcc was not found; set HANGANG_CRAY_MPI_INCLUDE."

HANGANG_LIBFABRIC_HOME="$(select_libfabric_home || true)"
[[ -n "${HANGANG_LIBFABRIC_HOME}" ]] \
    || hangang_env_fail "Cray libfabric was not found; expected HANGANG_LIBFABRIC_HOME or /opt/cray/libfabric/<version>."
if [[ -f "${HANGANG_LIBFABRIC_HOME}/lib64/libfabric.so.1" ]]; then
    HANGANG_LIBFABRIC_LIB="${HANGANG_LIBFABRIC_HOME}/lib64"
elif [[ -f "${HANGANG_LIBFABRIC_HOME}/lib/libfabric.so.1" ]]; then
    HANGANG_LIBFABRIC_LIB="${HANGANG_LIBFABRIC_HOME}/lib"
else
    hangang_env_fail "libfabric.so.1 is missing under ${HANGANG_LIBFABRIC_HOME}."
fi

# Cray MPICH's shared objects depend on libfabric.  On Hangang, a direct CC/ftn
# invocation after module load resolves it, but CMake FindMPI try_compile can
# invoke the linker without the implicit search path.  Export both runtime and
# link-time paths explicitly so child CMake processes are deterministic.
PATH="${HANGANG_LIBFABRIC_HOME}/bin:${PATH}"
LD_LIBRARY_PATH="${HANGANG_LIBFABRIC_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
LIBRARY_PATH="${HANGANG_LIBFABRIC_LIB}${LIBRARY_PATH:+:${LIBRARY_PATH}}"

CUDA_LIBRARY_PATHS=""
for candidate in "${CUDA_HOME}/lib64" "${CUDA_HOME}/lib" "${CUDA_HOME}"/targets/*/lib; do
    [[ -d "${candidate}" ]] || continue
    CUDA_LIBRARY_PATHS="${CUDA_LIBRARY_PATHS:+${CUDA_LIBRARY_PATHS}:}${candidate}"
done
if [[ -n "${CUDECOMP_NCCL_HOME}" ]]; then
    for candidate in "${CUDECOMP_NCCL_HOME}/lib" "${CUDECOMP_NCCL_HOME}/lib64"; do
        [[ -d "${candidate}" ]] || continue
        CUDA_LIBRARY_PATHS="${CUDA_LIBRARY_PATHS:+${CUDA_LIBRARY_PATHS}:}${candidate}"
    done
fi

PATH="${CUDA_HOME}/bin:${PATH}"
LD_LIBRARY_PATH="${CUDA_LIBRARY_PATHS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
CUDA_DEVICE_ORDER=PCI_BUS_ID

export HANGANG_TOOLCHAIN_MODE HANGANG_FC HANGANG_CXX HANGANG_CC
export HANGANG_MPI_FC HANGANG_MPI_CXX HANGANG_GPU_FLAGS
export HANGANG_CUDA_HOST_CXX HANGANG_CMAKE_BIN CUDA_VERSION
export CUDA_HOME CUDA_PATH NVHPC_CUDA_HOME NVCOMPILER_CUDA_HOME
export NVHPC_COMPILER_ROOT NVHPC_SDK_ROOT CUDECOMP_NCCL_HOME
export HANGANG_LIBFABRIC_HOME HANGANG_LIBFABRIC_LIB
export HANGANG_CRAY_MPI_INCLUDE
export CUDECOMP_NVSHMEM_HOME CUDA_DEVICE_ORDER PATH LD_LIBRARY_PATH LIBRARY_PATH

if [[ "${HANGANG_ENV_QUIET:-0}" != 1 ]]; then
    printf '[HANGANG-ENV] mode=%s arch=cc90 FC=%s CUDA=%s\n' \
        "${HANGANG_TOOLCHAIN_MODE}" "${HANGANG_FC}" "${CUDA_VERSION}"
fi
