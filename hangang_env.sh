#!/bin/bash
# Usage (in this shell): source ./hangang_env.sh
# Site-native, compiler-matched Hangang environment for the NP256 campaign.
# Never claim PASS when NVHPC and the selected CUDA toolkit are incompatible.
unset HANGANG_ENV_READY
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo '[ERROR] Use: source ./hangang_env.sh' >&2
    exit 2
fi
_hg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_hg_error() { printf '[ERROR] %s\n' "$*" >&2; return 2; }

# Driver 570.124.06 on natStr supports CUDA 12.8, NOT CUDA 13.1.
# Force the *whole* compile/transport stack to an ABI-consistent older set.
# Do not merely prepend CUDA 12 nvcc while keeping NVHPC 26.3 or MPICH 9.1 GTL.
if ! type module >/dev/null 2>&1; then
    for _hg_init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
        [[ -r "$_hg_init" ]] || continue
        source "$_hg_init"
        type module >/dev/null 2>&1 && break
    done
fi
if ! type module >/dev/null 2>&1; then
    _hg_error 'Environment Modules/Lmod is required.'
    return 2
fi

_hg_loaded_module() {
    local family="$1" mod
    local -a mods=()
    IFS=: read -r -a mods <<< "${LOADEDMODULES:-}"
    for mod in "${mods[@]}"; do
        case "$mod" in "$family"|"$family/"*) printf '%s\n' "$mod"; return 0 ;; esac
    done
    # Fallback if LOADEDMODULES is not populated by the login profile.
    module -t list 2>&1 | sed -n -E "s/^[[:space:]]*([0-9]+\))?[[:space:]]*(${family}(\/[^[:space:]]+)?).*/\2/p" | head -n 1
}
_hg_exact_module() {
    local family="$1" target="$2" current
    current="$(_hg_loaded_module "$family")"
    [[ "$current" == "$target" ]] && return 0
    if [[ -n "$current" ]]; then
        printf '[HANGANG-CUDA12] module swap %s -> %s\n' "$current" "$target"
        module swap "$current" "$target" || return 1
    else
        printf '[HANGANG-CUDA12] module load %s\n' "$target"
        module load "$target" || return 1
    fi
    hash -r
    current="$(_hg_loaded_module "$family")"
    [[ "$current" == "$target" ]] || { echo "[ERROR] module selected $current; expected $target" >&2; return 1; }
}

# Fresh login shells often start with PrgEnv-cray; switch without purge.
_hg_current_prgenv=''
for _hg_mod in ${LOADEDMODULES//:/ }; do
    case "$_hg_mod" in PrgEnv-*) _hg_current_prgenv="$_hg_mod" ;; esac
done
if [[ -z "$_hg_current_prgenv" ]]; then
    _hg_current_prgenv="$(module -t list 2>&1 | sed -n -E 's/^[[:space:]]*([0-9]+\))?[[:space:]]*(PrgEnv-[^[:space:]]+).*/\2/p' | head -n 1)"
fi
if [[ "$_hg_current_prgenv" != PrgEnv-nvidia* ]]; then
    if [[ -n "$_hg_current_prgenv" ]]; then
        module swap "$_hg_current_prgenv" PrgEnv-nvidia || { _hg_error 'Cannot swap to PrgEnv-nvidia'; return 2; }
    else
        module load PrgEnv-nvidia || { _hg_error 'Cannot load PrgEnv-nvidia'; return 2; }
    fi
fi
# The PrgEnv-nvidia module may auto-load nvidia/26.3. Change it afterward.
_hg_exact_module nvidia nvidia/25.3 || { _hg_error 'Cannot activate nvidia/25.3'; return 2; }
_hg_exact_module cray-mpich cray-mpich/9.0.1 || { _hg_error 'Cannot activate cray-mpich/9.0.1'; return 2; }

# Prevent stale CUDA-13/MPI-9.1 runtime paths from an earlier `source`.
_hg_prune_paths() {
    local var value part rebuilt
    for var in PATH LD_LIBRARY_PATH LIBRARY_PATH CPATH CMAKE_PREFIX_PATH; do
        value="${!var:-}"; rebuilt=''
        while IFS= read -r part; do
            [[ -n "$part" ]] || continue
            case "$part" in
                */hpc_sdk/Linux_aarch64/26.3/*|*/pe/mpich/9.1.0/*|*/cuda-13*/*) continue ;;
            esac
            rebuilt="${rebuilt:+$rebuilt:}$part"
        done < <(printf '%s\n' "${value//:/$'\n'}")
        printf -v "$var" '%s' "$rebuilt"
        export "$var"
    done
}
_hg_prune_paths
hash -r
for _hg_check in nvfortran nvc++ ftn CC; do
    command -v "$_hg_check" >/dev/null 2>&1 || { _hg_error "Missing tool after module swap: $_hg_check"; return 2; }
done
if ! command -v cmake >/dev/null 2>&1; then
    module load cmake/4.2.3 || { _hg_error 'Cannot load cmake/4.2.3.'; return 2; }
fi
# IMPORTANT: merely finding /usr/bin/gcc is insufficient.  NVHPC uses the
# selected GNU libstdc++ headers, and the default system GCC on new Hangang
# login nodes may lack the C++17 <filesystem> header needed by cuDecomp.
# The validated beta toolchain included gcc-native/14; request it explicitly.
module load gcc-native/14 || { _hg_error 'Cannot load gcc-native/14 (check module conflicts).'; return 2; }
# Verify the Python *version*, not merely command existence. The Slurm
# campaign and its helper scripts require Python >= 3.10; /usr/bin/python3
# can exist yet be too old for postponed annotations and builtin generics.
source "$_hg_root/tools/ensure_python.sh" || { _hg_error 'Python 3.10+ runtime selection failed.'; return 2; }
hash -r
for _hg_cmd in nvfortran nvc++ ftn CC cc gcc g++ cmake python3 sbatch; do
    command -v "$_hg_cmd" >/dev/null 2>&1 || { _hg_error "Missing tool: $_hg_cmd"; return 2; }
done

# Determine the *actual* NVHPC SDK that nvfortran (and thus Cray ftn) uses.
_hg_nvfortran_bin="$(readlink -f "$(command -v nvfortran)")"
_hg_sdk="$(cd "$(dirname "$_hg_nvfortran_bin")/../.." && pwd -P)"
_hg_nvver="${_hg_sdk##*/}"
[[ -d "$_hg_sdk/cuda" && "$_hg_nvver" =~ ^[0-9]+\.[0-9]+$ ]] || {
    _hg_error "Cannot infer NVHPC SDK from $_hg_nvfortran_bin (root=$_hg_sdk)."; return 2;
}
# The older MPICH 9.0.1 GTL must link against libcudart.so.12.
# Do NOT use /opt/cray/pe/lib64/libmpi_gtl_cuda.so.0 blindly: on this
# site's November image that global symlink resolves to CUDA 13.
_hg_gtl_so=''
_hg_gtl_major=''
_hg_mpi_root="${CRAY_MPICH_ROOTDIR:-/opt/cray/pe/mpich/9.0.1}"
for _hg_gtl_candidate in \
    "${HANGANG_MPI_GTL_SO:-}" \
    "$_hg_mpi_root/gtl/lib/libmpi_gtl_cuda.so" \
    "$_hg_mpi_root/gtl/lib/libmpi_gtl_cuda.so.0" \
    /opt/cray/pe/mpich/9.0.1/gtl/lib/libmpi_gtl_cuda.so \
    /opt/cray/pe/mpich/9.0.1/gtl/lib/libmpi_gtl_cuda.so.0; do
    [[ -n "$_hg_gtl_candidate" && -f "$_hg_gtl_candidate" ]] || continue
    _hg_needed="$(readelf -d "$_hg_gtl_candidate" 2>/dev/null | sed -n 's/.*Shared library: \[libcudart\.so\.\([0-9][0-9]*\)\].*/\1/p' | head -n 1)"
    [[ "$_hg_needed" == 12 ]] || continue
    _hg_gtl_so="$_hg_gtl_candidate"
    _hg_gtl_major="$_hg_needed"
    break
done
if [[ -z "$_hg_gtl_so" ]]; then
    echo '[HANGANG-CUDA12] No CUDA-12 Cray GTL detected in known MPICH 9.0.1 locations.' >&2
    echo 'Inspect: find /opt/cray/pe/mpich/9.0.1 -name "libmpi_gtl_cuda.so*" -print' >&2
    echo 'For each file: readelf -d FILE | grep libcudart' >&2
    _hg_error 'CUDA-12 build cannot use a GTL linked to libcudart.so.13; please supply HANGANG_MPI_GTL_SO to a real CUDA-12 GTL.'
    return 2
fi
_hg_nvver_expected=25.3
if [[ "$_hg_nvver" != "$_hg_nvver_expected" ]]; then
    _hg_error "Wrong compiler: $_hg_nvver (expected 25.3); inspect module list and command -v nvfortran"; return 2
fi
_hg_cuda_choices=(12.8)
export HANGANG_MPI_GTL_SO="$_hg_gtl_so"
printf '[HANGANG-CUDA12] Cray MPICH 9.0.1 GTL: %s (needs libcudart.so.12)\n' "$_hg_gtl_so"
_hg_cuda_dir="$_hg_sdk/cuda/12.8"
if [[ ! -x "$_hg_cuda_dir/bin/nvcc" ]]; then
    _hg_error "NVHPC 25.3 CUDA 12.8 nvcc missing: $_hg_cuda_dir/bin/nvcc"; return 2
fi
_hg_cuda_ver="$("$_hg_cuda_dir/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
export PATH="$_hg_cuda_dir/bin:$PATH"
hash -r
if [[ "$_hg_cuda_ver" != '12.8' ]]; then
    _hg_error "Wrong CUDA nvcc version $_hg_cuda_ver (wanted 12.8)"; return 2
fi
_hg_cudart_dir=''
for _hg_cuda_candidate in "$_hg_cuda_dir/lib64" "$_hg_cuda_dir/lib" "$_hg_cuda_dir"/targets/*/lib; do
    [[ -d "$_hg_cuda_candidate" ]] || continue
    if [[ -e "$_hg_cuda_candidate/libcudart.so.12" ]]; then
        _hg_cudart_dir="$_hg_cuda_candidate"
        break
    fi
done
if [[ -z "$_hg_cudart_dir" ]]; then
    _hg_error 'CUDA 12.8 libcudart.so.12 missing; refusing to build'; return 2
fi
printf '[HANGANG-CUDA12] CUDA runtime: %s/libcudart.so.12\n' "$_hg_cudart_dir"
# Always override inherited paths from any previous CUDA-13 environment.
export HANGANG_MPI_GTL_LIB_DIR="$(cd "$(dirname "$_hg_gtl_so")" && pwd -P)"
export HANGANG_CUDA_HOME="$_hg_cuda_dir"
export HANGANG_CUDA_TARGET=12.8
# Derive the active MPICH include directory (never use 9.0.1 headers against a
# 9.1.0 Cray MPICH linker).  Prefer the active module's version and Cray's env.
_hg_mpi_version=''
_hg_loaded_modules="${LOADEDMODULES:-}"
for _hg_mod in ${_hg_loaded_modules//:/ }; do
    case "$_hg_mod" in cray-mpich/*) _hg_mpi_version="${_hg_mod#cray-mpich/}" ;; esac
done
if [[ -z "$_hg_mpi_version" ]]; then
    _hg_mpi_version="$(module -t list 2>&1 | sed -n 's/^cray-mpich\/\([0-9][0-9.]*\).*$/\1/p' | tail -n 1)"
fi
_hg_mpi_include=''
_hg_candidates=()
# Cray's active MPICH root takes precedence over potentially stale module
# bookkeeping (the last log linked against MPICH 9.1.0 even while the old
# setup requested 9.0.1).
for _hg_base in /opt/cray/pe/mpich/9.0.1/ofi/nvidia/* "${CRAY_MPICH_DIR:-}" "${CRAY_MPICH_PREFIX:-}" "${CRAY_MPICH_ROOTDIR:-}"; do
    if [[ -n "$_hg_base" ]]; then
        _hg_candidates+=("$_hg_base/include")
    fi
done
if [[ -n "$_hg_mpi_version" ]]; then
    _hg_candidates+=(/opt/cray/pe/mpich/"$_hg_mpi_version"/ofi/nvidia/*/include)
fi
for _hg_candidate in "${_hg_candidates[@]}"; do
    if [[ -f "$_hg_candidate/mpi.h" && "$_hg_candidate" == *"/9.0.1/"* ]]; then
        _hg_mpi_include="$_hg_candidate"
        break
    fi
done
if [[ -z "$_hg_mpi_include" ]]; then
    _hg_error "Cannot locate headers for active Cray MPI (${_hg_mpi_version:-unknown}); inspect module list and CRAY_MPICH_DIR."; return 2
fi

# NVHPC SDK keeps cuFFT/cuBLAS/cuRAND in math_libs/, NOT necessarily in
# cuda/<version>/lib64.  The Cray/NVHPC final linker needs an explicit -L.
# Find one directory that actually contains the four SONAME linker symlinks.
_hg_math_root="$_hg_sdk/math_libs/$_hg_cuda_ver"
_hg_math_lib_dir=''
for _hg_math_candidate in \
    "$_hg_math_root/lib64" "$_hg_math_root/lib" \
    "$_hg_math_root"/targets/*/lib \
    "$_hg_cuda_dir/lib64" "$_hg_cuda_dir/lib" \
    "$_hg_cuda_dir"/targets/*/lib; do
    [[ -d "$_hg_math_candidate" ]] || continue
    _hg_math_ok=1
    for _hg_math_name in cufft cublas cublasLt curand; do
        if [[ ! -f "$_hg_math_candidate/lib${_hg_math_name}.so" ]]; then
            _hg_math_ok=0
            break
        fi
    done
    if [[ "$_hg_math_ok" == 1 ]]; then
        _hg_math_lib_dir="$(cd "$_hg_math_candidate" && pwd -P)"
        break
    fi
done
if [[ -z "$_hg_math_lib_dir" ]]; then
    _hg_error "Missing CUDA $_hg_cuda_ver math libraries (libcufft.so, libcublas.so, libcublasLt.so, libcurand.so) under $_hg_math_root or $_hg_cuda_dir. Ask site staff for the CUDA math_libs path matching this toolkit."; return 2
fi
export HANGANG_CUDA_MATH_LIB_DIR="$_hg_math_lib_dir"
# Official NVHPC override for the bundled version-matched math libraries.
if [[ -d "$_hg_math_root" ]]; then
    export NVCOMPILER_MATH_LIBS_HOME="$_hg_math_root"
fi
# Pick NCCL from the *same* SDK/CUDA set as NVHPC.  The loader will otherwise
# search under this same SDK; do not silently prepend old 25.3 NCCL libraries.
_hg_nccl="$_hg_sdk/comm_libs/$_hg_cuda_ver/nccl"
if [[ ! -f "$_hg_nccl/include/nccl.h" ]]; then
    _hg_nccl=''
fi
export SUITE_ROOT="$_hg_root"
export HANGANG_TOOLCHAIN=cray
# Explicitly disable stale 25.3/9.0.1 module lists from the old site config.
# Runtime jobs inherit the selected SDK paths via Slurm --export=ALL.
export HANGANG_MODULES=''
export HANGANG_CUDA_HOME="$_hg_cuda_dir"
export HANGANG_NCCL_HOME="$_hg_nccl"
export HANGANG_CRAY_MPI_INCLUDE="$_hg_mpi_include"
export HANGANG_LIBFABRIC_HOME="${HANGANG_LIBFABRIC_HOME:-/opt/cray/libfabric/2.3.1}"
export HANGANG_CMAKE="$(command -v cmake)"
export HANGANG_GPUS_PER_NODE=4
export MAX_ACTIVE_GPUS=256
# Let the site's account/partition/QOS be operator-selected.
source "$_hg_root/scripts/load_hangang_env.sh" || { _hg_error 'load_hangang_env.sh failed.'; return 2; }
# Check again AFTER load_hangang_env.sh, because it can modify PATH/modules.
_hg_after="$(cd "$(dirname "$(readlink -f "$(command -v nvfortran)")")/../.." && pwd -P)"
if [[ "$_hg_after" != "$_hg_sdk" || "${CUDA_HOME:-}" != "$_hg_cuda_dir" || "${CUDA_VERSION:-}" != "$_hg_cuda_ver" ]]; then
    _hg_error "Mixed compiler/CUDA after setup: compiler=$_hg_after CUDA_HOME=${CUDA_HOME:-unset} CUDA_VERSION=${CUDA_VERSION:-unset}; expected $_hg_sdk + $_hg_cuda_dir."; return 2
fi
if [[ -z "${CUDECOMP_NCCL_HOME:-}" ]]; then
    _hg_error "NCCL not found in SDK $_hg_sdk for CUDA $_hg_cuda_ver."; return 2
fi
case "${CUDECOMP_NCCL_HOME}" in
    "$_hg_sdk"/*) ;;
    *) _hg_error "NCCL belongs to a different NVHPC SDK: ${CUDECOMP_NCCL_HOME} vs $_hg_sdk."; return 2 ;;
esac
# The runtime loader uses LD_LIBRARY_PATH; the linker uses -L (in the
# Makefiles below). Include LIBRARY_PATH as additional fallback only.
export LD_LIBRARY_PATH="$HANGANG_MPI_GTL_LIB_DIR:$_hg_cudart_dir:$HANGANG_CUDA_MATH_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$HANGANG_MPI_GTL_LIB_DIR:$_hg_cudart_dir:$HANGANG_CUDA_MATH_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
printf '[HANGANG-ENV] CUDA math libraries: %s\n' "$HANGANG_CUDA_MATH_LIB_DIR"
# Bind *both* compilers to the GNU 14 toolchain and check that the Cray/NVHPC
# C++ wrapper actually sees its C++17 STL. This catches <filesystem> errors
# BEFORE a long CUDA build, rather than after cuDecomp reaches ~75%.
export HANGANG_GCC_COMPILER="$(command -v gcc)"
export HANGANG_GXX_COMPILER="$(command -v g++)"
_hg_gcc_version="$($HANGANG_GCC_COMPILER -dumpfullversion -dumpversion | head -n 1)"
_hg_gxx_version="$($HANGANG_GXX_COMPILER -dumpfullversion -dumpversion | head -n 1)"
if [[ ! "$_hg_gcc_version" =~ ^14\. || ! "$_hg_gxx_version" =~ ^14\. ]]; then
    _hg_error "gcc-native/14 did not become active: gcc=$HANGANG_GCC_COMPILER ($_hg_gcc_version), g++=$HANGANG_GXX_COMPILER ($_hg_gxx_version)"; return 2
fi
_hg_probe_dir="$_hg_root/_build/compiler_probe"
mkdir -p "$_hg_probe_dir"
printf '#include <filesystem>\nint main() { std::filesystem::path p("."); return p.empty(); }\n' > "$_hg_probe_dir/test_filesystem.cpp"
if ! "$HANGANG_MPI_CXX" --gcc-toolchain="$HANGANG_GCC_COMPILER" -std=c++17 -c \
     "$_hg_probe_dir/test_filesystem.cpp" -o "$_hg_probe_dir/test_filesystem.o" \
     > "$_hg_probe_dir/test_filesystem.log" 2>&1; then
    cat "$_hg_probe_dir/test_filesystem.log" >&2
    _hg_error "NVHPC/Cray C++ cannot compile <filesystem> with $HANGANG_GCC_COMPILER. Do not start make; see _build/compiler_probe/test_filesystem.log."; return 2
fi
printf '[PASS] NVHPC/Cray C++17 <filesystem> probe (GCC %s: %s)\n' "$_hg_gcc_version" "$HANGANG_GCC_COMPILER"
# Exercise the actual Fortran GPU-aware MPI link driver used by CaNS,
# rather than a plain CC/ftn link probe that can pass while CUDA GTL fails.
_hg_probe_ftn="$_hg_probe_dir/test_cray_cuda_link.f90"
printf 'program cuda_mpi_link_probe\nend program cuda_mpi_link_probe\n' > "$_hg_probe_ftn"
if ! "$HANGANG_MPI_FC" -acc -cuda -gpu=cc90 \
     "$_hg_probe_ftn" "-L$HANGANG_CUDA_MATH_LIB_DIR" \
     "-Wl,-rpath,$HANGANG_CUDA_MATH_LIB_DIR" -cudalib=cufft \
     -Wl,--no-as-needed "$HANGANG_MPI_GTL_SO" -Wl,--as-needed \
     "-Wl,-rpath,$(dirname "$HANGANG_MPI_GTL_SO")" \
     -o "$_hg_probe_dir/test_cray_cuda_link.exe" \
     > "$_hg_probe_dir/test_cray_cuda_link.log" 2>&1; then
    cat "$_hg_probe_dir/test_cray_cuda_link.log" >&2
    _hg_error 'Cray/NVHPC GPU-aware Fortran link probe failed; refusing to start full build. See _build/compiler_probe/test_cray_cuda_link.log.'
    return 2
fi
if ! readelf -d "$_hg_probe_dir/test_cray_cuda_link.exe" | grep -qE 'NEEDED.*libmpi_gtl_cuda\.so'; then
    _hg_error 'Cray GPU-aware Fortran link probe lacks a DT_NEEDED dependency on libmpi_gtl_cuda.'; return 2
fi
if ldd "$_hg_probe_dir/test_cray_cuda_link.exe" 2>&1 | grep -E 'libcudart\.so\.[0-9]+ => not found' >/dev/null; then
    ldd "$_hg_probe_dir/test_cray_cuda_link.exe" >&2
    _hg_error 'Compiled GPU-aware Fortran executable has unresolved CUDA runtime.'
    return 2
fi
printf '[PASS] Cray GPU-aware Fortran/CUDA-%s link probe (MPI GTL needs libcudart.so.%s)\n' \
    "$_hg_cuda_ver" "$_hg_gtl_major"
export HANGANG_NVHPC_VERSION="$_hg_nvver"
export HANGANG_ENV_READY=1
printf '[HANGANG-ENV] NVHPC=%s CUDA=%s MPI include=%s\n' "$_hg_nvver" "$_hg_cuda_ver" "$_hg_mpi_include"
printf '[PASS] Compiler/CUDA/MPI versions are consistent.\n'
unset _hg_mod _hg_cmd _hg_check _hg_prgenv_cray _hg_prgenv_changed _hg_init _hg_base _hg_candidate _hg_candidates _hg_ver _hg_cuda_choices _hg_loaded_modules
unset _hg_root _hg_sdk _hg_nvver _hg_nvfortran_bin _hg_cuda_dir _hg_cuda_ver _hg_mpi_version _hg_mpi_include _hg_nccl _hg_after _hg_gcc_version _hg_gxx_version _hg_probe_dir
unset _hg_math_root _hg_math_lib_dir _hg_math_candidate _hg_math_name _hg_math_ok
unset _hg_current_prgenv _hg_mpi_root _hg_nvver_expected
unset -f _hg_loaded_module _hg_exact_module _hg_prune_paths
unset _hg_gtl_so _hg_gtl_major _hg_gtl_candidate _hg_needed _hg_cudart_dir _hg_cuda_candidate _hg_probe_ftn
unset -f _hg_error
