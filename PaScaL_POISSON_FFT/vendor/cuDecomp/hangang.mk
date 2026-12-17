# Hangang wrapper for the vendored cuDecomp CMake project.
SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all
BUILD_JOBS ?= 8
ROOT ?= $(abspath ../../..)

.PHONY: all
all:
	set -euo pipefail
	CUDECOMP_SOURCE="$(CURDIR)"
	CUDECOMP_INSTALL="$(ROOT)/_install/cudecomp"
	BUILD_ROOT="$(ROOT)/_build"
	BIN_INSTALL="$(ROOT)/_install/bin"

	for v in HANGANG_MPI_CXX HANGANG_MPI_FC HANGANG_CMAKE_BIN CUDA_HOME CUDA_VERSION HANGANG_CUDA_HOST_CXX HANGANG_LIBFABRIC_LIB HANGANG_CRAY_MPI_INCLUDE; do
	  [[ -n "$${!v:-}" ]] || { echo "[ERROR] missing environment variable: $$v" >&2; exit 2; }
	done

	compiler_tag="$$(nvfortran --version 2>&1 | sed -n '1s/[^0-9]*\([0-9][0-9.]*\).*/\1/p' | tr '.' '_')"
	compiler_tag="$${compiler_tag:-unknown}"
	CUDECOMP_BUILD="$$BUILD_ROOT/cudecomp_vendored_2d8e1cb_cuda$${CUDA_VERSION//./_}_cc90_nvhpc$${compiler_tag}_cray"
	mkdir -p "$$BUILD_ROOT" "$$CUDECOMP_INSTALL" "$$BIN_INSTALL"

	# Keep the exact Hangang-tested compiler contract from 02_build_both_hangang.sh:
	# Cray CC/ftn are CMake's language compilers for cuDecomp.
	if [[ -f "$$CUDECOMP_BUILD/CMakeCache.txt" ]]; then
	  cached_cxx="$$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$$CUDECOMP_BUILD/CMakeCache.txt" | head -n 1)"
	  cached_fc="$$(sed -n 's/^CMAKE_Fortran_COMPILER:FILEPATH=//p' "$$CUDECOMP_BUILD/CMakeCache.txt" | head -n 1)"
	  if [[ "$$cached_cxx" != "$$HANGANG_MPI_CXX" || "$$cached_fc" != "$$HANGANG_MPI_FC" ]]; then
	    echo "[INFO] Removing incompatible cuDecomp cache: CXX=$${cached_cxx:-unset} FC=$${cached_fc:-unset}"
	    rm -rf "$$CUDECOMP_BUILD"
	  fi
	fi

	gcc_toolchain_compiler="$${HANGANG_GCC_COMPILER:-$$(command -v gcc)}"
	[[ -x "$$gcc_toolchain_compiler" ]] || { echo '[ERROR] Selected gcc toolchain is unavailable.' >&2; exit 2; }
	echo "[INFO] cuDecomp NVHPC host GCC: $$gcc_toolchain_compiler ($$("$$gcc_toolchain_compiler" -dumpfullversion -dumpversion))"
	FABRIC_FLAGS="-Wl,-rpath-link,$$HANGANG_LIBFABRIC_LIB -Wl,-rpath,$$HANGANG_LIBFABRIC_LIB"

	# Same early MPI link probes as the successful beta-test build path.
	probe="$$BUILD_ROOT/mpi_link_probe"
	rm -rf "$$probe"; mkdir -p "$$probe"
	printf '%s\n' \
	  '#include <mpi.h>' \
	  'int main(int argc, char **argv) { MPI_Init(&argc, &argv); MPI_Finalize(); return 0; }' \
	  > "$$probe/probe.cpp"
	printf '%s\n' \
	  'program probe' \
	  '  use mpi' \
	  '  implicit none' \
	  '  integer :: ierr' \
	  '  call MPI_Init(ierr)' \
	  '  call MPI_Finalize(ierr)' \
	  'end program probe' \
	  > "$$probe/probe.f90"
	"$$HANGANG_MPI_CXX" "--gcc-toolchain=$$gcc_toolchain_compiler" "$$probe/probe.cpp" $$FABRIC_FLAGS -o "$$probe/probe_cpp.x"
	"$$HANGANG_MPI_FC" -Mlarge_arrays "$$probe/probe.f90" $$FABRIC_FLAGS -o "$$probe/probe_ftn.x"
	if ldd "$$probe/probe_cpp.x" 2>&1 | grep -q 'not found'; then
	  echo '[ERROR] MPI probe has unresolved shared libraries.' >&2; exit 2
	fi
	echo '[PASS] Cray CC/ftn MPI link probes'

	printf '%s\n' \
	  '#include <mpi.h>' \
	  '__global__ void noop_kernel() {}' \
	  'int main() { noop_kernel<<<1,1>>>(); return 0; }' \
	  > "$$probe/probe_cuda_mpi.cu"
	"$$CUDA_HOME/bin/nvcc" -std=c++17 -arch=sm_90 -ccbin "$$HANGANG_CUDA_HOST_CXX" \
	  "-I$$HANGANG_CRAY_MPI_INCLUDE" -c "$$probe/probe_cuda_mpi.cu" -o "$$probe/probe_cuda_mpi.o"
	echo '[PASS] nvcc Cray-MPI header probe'

	cmake_args=(
	  "-S" "$$CUDECOMP_SOURCE"
	  "-B" "$$CUDECOMP_BUILD"
	  "-DCMAKE_BUILD_TYPE=Release"
	  "-DCMAKE_CXX_FLAGS=--gcc-toolchain=$$gcc_toolchain_compiler"
	  "-DCMAKE_EXE_LINKER_FLAGS=$$FABRIC_FLAGS"
	  "-DCMAKE_SHARED_LINKER_FLAGS=$$FABRIC_FLAGS"
	  "-DCMAKE_MODULE_LINKER_FLAGS=$$FABRIC_FLAGS"
	  "-DCMAKE_INSTALL_PREFIX=$$CUDECOMP_INSTALL"
	  "-DCMAKE_CXX_COMPILER=$$HANGANG_MPI_CXX"
	  "-DCMAKE_Fortran_COMPILER=$$HANGANG_MPI_FC"
	  "-DCMAKE_CUDA_COMPILER=$$CUDA_HOME/bin/nvcc"
	  "-DCMAKE_CUDA_HOST_COMPILER=$$HANGANG_CUDA_HOST_CXX"
	  "-DCMAKE_CUDA_ARCHITECTURES=90"
	  "-DCMAKE_CUDA_FLAGS=-lineinfo"
	  "-DCUDECOMP_MPI_INCLUDE_DIR=$$HANGANG_CRAY_MPI_INCLUDE"
	  "-DCMAKE_Fortran_FLAGS=-Mlarge_arrays"
	  "-DNVHPC_CUDA_VERSION=$$CUDA_VERSION"
	  "-DCUDECOMP_CUDA_CC_LIST=90"
	  "-DCUDECOMP_BUILD_FORTRAN=ON"
	  "-DCUDECOMP_BUILD_EXTRAS=OFF"
	  "-DCUDECOMP_ENABLE_NVTX=OFF"
	  "-DCUDECOMP_ENABLE_NVSHMEM=OFF"
	)
	library_hints=("$$HANGANG_LIBFABRIC_LIB")
	if [[ -n "$${CUDECOMP_NCCL_HOME:-}" ]]; then
	  for d in "$$CUDECOMP_NCCL_HOME/lib" "$$CUDECOMP_NCCL_HOME/lib64"; do [[ -d "$$d" ]] && library_hints+=("$$d"); done
	  cmake_args+=( -DCUDECOMP_NCCL_HOME="$$CUDECOMP_NCCL_HOME" )
	fi
	library_path="$$(IFS=';'; printf '%s' "$${library_hints[*]}")"
	cmake_args+=( -DCMAKE_LIBRARY_PATH="$$library_path" )

	"$$HANGANG_CMAKE_BIN" "$${cmake_args[@]}"
	"$$HANGANG_CMAKE_BIN" --build "$$CUDECOMP_BUILD" --parallel "$(BUILD_JOBS)"
	"$$HANGANG_CMAKE_BIN" --install "$$CUDECOMP_BUILD"

	for f in "$$CUDECOMP_INSTALL/include/cudecomp.mod" "$$CUDECOMP_INSTALL/lib/libcudecomp.so" "$$CUDECOMP_INSTALL/lib/libcudecomp_fort.so"; do
	  [[ -f "$$f" ]] || { echo "[ERROR] missing cuDecomp output: $$f" >&2; exit 3; }
	done
	echo '[PASS] cuDecomp built and installed.'
