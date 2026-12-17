# KISTI Hangang GH200 top-level build orchestrator.
#
# IMPORTANT: keep this top-level filename exactly as "Makefile".
# Then the operator only needs:
#
#     make
#
# The actual component build logic is split into local "hangang.mk" wrappers:
#   PaScaL_POISSON_FFT/vendor/cuDecomp/hangang.mk
#   CaNS/dependencies/2decomp-fft/hangang.mk
#   CaNS/hangang.mk
#   PaScaL_POISSON_FFT/hangang.mk
#   tools/hangang.mk
#
# This reproduces the build contract of the Hangang-tested
# 02_build_both_hangang.sh without invoking that build script.

SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all

BUILD_JOBS ?= 8
ROOT := $(abspath $(CURDIR))

.PHONY: all build verify clean-build help

all: build

build:
	set -euo pipefail
	cd "$(ROOT)"

	# Step 1 must have run in the current shell before `make`.
	# Crucially: do not purge and reload modules here; that destroyed the
	# verified environment and reintroduced the 26.3/9.1.0 conflicts.
	if [[ "$${HANGANG_ENV_READY:-}" != 1 ]]; then
	  echo '[ERROR] Run: source ./hangang_env.sh   (then make)' >&2
	  exit 2
	fi
	for v in HANGANG_MPI_CXX HANGANG_MPI_FC HANGANG_CMAKE_BIN CUDA_HOME CUDA_VERSION HANGANG_CUDA_HOST_CXX HANGANG_LIBFABRIC_LIB HANGANG_CRAY_MPI_INCLUDE HANGANG_MPI_GTL_SO; do
	  [[ -n "$${!v:-}" ]] || { echo "[ERROR] missing environment variable: $$v" >&2; exit 2; }
	done
	for x in nvfortran nvc++ nvcc ftn CC cc gcc g++ python3; do
	  command -v "$$x" >/dev/null 2>&1 || { echo "[ERROR] missing tool: $$x" >&2; exit 2; }
	done
	[[ -x "$$HANGANG_CMAKE_BIN" ]] || { echo "[ERROR] CMake executable missing: $$HANGANG_CMAKE_BIN" >&2; exit 2; }
	[[ -x "$$CUDA_HOME/bin/nvcc" ]] || { echo "[ERROR] nvcc missing: $$CUDA_HOME" >&2; exit 2; }
	[[ "$$CUDA_VERSION" == 12.8 && "$${HANGANG_NVHPC_VERSION:-}" == 25.3 ]] || { echo '[ERROR] Require CUDA 12.8 / NVHPC 25.3 for natStr driver R570.' >&2; exit 2; }
	[[ -f "$$HANGANG_LIBFABRIC_LIB/libfabric.so.1" ]] || { echo '[ERROR] libfabric.so.1 not found.' >&2; exit 2; }
	[[ -f "$$HANGANG_CRAY_MPI_INCLUDE/mpi.h" ]] || { echo '[ERROR] Cray MPICH mpi.h not found.' >&2; exit 2; }
	[[ -f "$$HANGANG_MPI_GTL_SO" ]] || { echo '[ERROR] Cray MPI CUDA GTL library not found.' >&2; exit 2; }

	mkdir -p "$(ROOT)/_build" "$(ROOT)/_install/bin"

	echo '============================================================'
	echo ' Hangang GH200 hierarchical Make build'
	echo '============================================================'
	echo "ROOT             = $(ROOT)"
	echo "BUILD_JOBS       = $(BUILD_JOBS)"
	echo "CMake            = $$HANGANG_CMAKE_BIN"
	"$$HANGANG_CMAKE_BIN" --version | head -n 1
	echo "MPI C++ wrapper  = $$HANGANG_MPI_CXX"
	echo "MPI Fortran      = $$HANGANG_MPI_FC"
	echo "CUDA             = $$CUDA_HOME ($$CUDA_VERSION)"
	echo

	# 1) shared cuDecomp (CMake wrapper)
	$(MAKE) -C "$(ROOT)/PaScaL_POISSON_FFT/vendor/cuDecomp" -f hangang.mk \
	  ROOT="$(ROOT)" BUILD_JOBS="$(BUILD_JOBS)"

	# 2) 2DECOMP&FFT (CMake wrapper)
	$(MAKE) -C "$(ROOT)/CaNS/dependencies/2decomp-fft" -f hangang.mk \
	  ROOT="$(ROOT)" BUILD_JOBS="$(BUILD_JOBS)"

	# Shared cuDecomp runtime libraries are needed by both application builds.
	export LD_LIBRARY_PATH="$(ROOT)/_install/cudecomp/lib:$$LD_LIBRARY_PATH"

	# 3) CaNS perf + profile (wrapper around the original CaNS/Makefile)
	$(MAKE) -C "$(ROOT)/CaNS" -f hangang.mk \
	  ROOT="$(ROOT)" BUILD_JOBS="$(BUILD_JOBS)"

	# 4) PaScaL perf + profile (wrapper around original PaScaL makefile)
	$(MAKE) -C "$(ROOT)/PaScaL_POISSON_FFT" -f hangang.mk \
	  ROOT="$(ROOT)" BUILD_JOBS="$(BUILD_JOBS)"

	# 5) GPU/MPI preflight utility
	$(MAKE) -C "$(ROOT)/tools" -f hangang.mk \
	  ROOT="$(ROOT)" BUILD_JOBS="$(BUILD_JOBS)"

	# Final linkage/output checks, equivalent to the tail of 02_build_both_hangang.sh.
	executables=(
	  "$(ROOT)/_install/bin/cans_perf"
	  "$(ROOT)/_install/bin/cans_profile"
	  "$(ROOT)/_install/bin/pascal_perf"
	  "$(ROOT)/_install/bin/pascal_profile"
	  "$(ROOT)/_install/bin/gpu_mpi_preflight"
	)
	for executable in "$${executables[@]}"; do
	  [[ -x "$$executable" ]] || { echo "[ERROR] Missing executable: $$executable" >&2; exit 6; }
	  if ldd "$$executable" 2>&1 | grep -q 'not found'; then
	    echo "[ERROR] Unresolved shared library in $$executable:" >&2
	    ldd "$$executable" 2>&1 | grep 'not found' >&2 || true
	    exit 7
	  fi
	done

	linkage_report="$(ROOT)/build_linkage.txt"
	{
	  printf 'toolchain_mode=%s\n' "$$HANGANG_TOOLCHAIN_MODE"
	  for executable in "$${executables[@]}"; do
	    printf '\n[%s]\n' "$$executable"
	    ldd "$$executable" 2>&1 || true
	  done
	} > "$$linkage_report"

	cray_gtl_status=NOT_OBSERVED_DEVICE_BUFFER_PREFLIGHT_REQUIRED
	if grep -qiE 'mpi_gtl.*cuda|gtl.*cuda' "$$linkage_report"; then
	  cray_gtl_status=OBSERVED_IN_LINKAGE
	fi

	# Official builds must not contain managed/unified-memory flags.
	if grep -ERn -- '-gpu=[^[:space:]]*(managed|unified)|mem:(managed|unified)' \
	  "$(ROOT)/_build" \
	  "$(ROOT)/CaNS/configs" \
	  "$(ROOT)/PaScaL_POISSON_FFT/makefile.inc" \
	  "$(ROOT)/PaScaL_POISSON_FFT/PaScaL_TDMA/Makefile.inc"; then
	  echo '[ERROR] Managed/unified-memory flags detected in official build.' >&2
	  exit 8
	fi

	manifest="$(ROOT)/build_manifest.txt"
	{
	  printf 'status=PASS\n'
	  printf 'suite_version=hangang_gh200_np256_make_hierarchy\n'
	  printf 'timestamp_utc=%s\n' "$$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	  printf 'host_arch=%s\n' "$$(uname -m)"
	  printf 'toolchain_mode=%s\n' "$$HANGANG_TOOLCHAIN_MODE"
	  printf 'mpi_fortran=%s\n' "$$HANGANG_MPI_FC"
	  printf 'mpi_cxx=%s\n' "$$HANGANG_MPI_CXX"
	  printf 'nvfortran_version=%s\n' "$$(nvfortran --version 2>&1 | head -n 1)"
	  printf 'cmake=%s\n' "$$HANGANG_CMAKE_BIN"
	  printf 'cmake_version=%s\n' "$$($$HANGANG_CMAKE_BIN --version | head -n 1)"
	  printf 'cuda_home=%s\n' "$$CUDA_HOME"
	  printf 'cuda_version=%s\n' "$$CUDA_VERSION"
	  printf 'nvhpc_sdk_version=%s\n' "$${HANGANG_NVHPC_VERSION:-unknown}"
	  printf 'gpu_arch=cc90\n'
	  printf 'gpu_flags=%s\n' "$$HANGANG_GPU_FLAGS"
	  printf 'managed_memory=FORBIDDEN_AND_NOT_ENABLED\n'
	  printf 'cray_cuda_gtl=%s\n' "$$cray_gtl_status"
	  printf 'linkage_report=%s\n' "$$linkage_report"
	  sha256sum "$${executables[@]}" \
	    "$(ROOT)/_install/cudecomp/lib/libcudecomp.so" \
	    "$(ROOT)/_install/cudecomp/lib/libcudecomp_fort.so"
	} > "$$manifest"

	printf 'PASS\n' > "$(ROOT)/BUILD_COMPLETED"
	echo '[PASS] Shared cuDecomp, CaNS perf/profile, PaScaL perf/profile, and MPI GPU preflight built for cc90.'
	echo "[INFO] $$manifest"

verify:
	@set -e; \
	test -f "$(ROOT)/BUILD_COMPLETED"; \
	grep -qx PASS "$(ROOT)/BUILD_COMPLETED"; \
	for x in cans_perf cans_profile pascal_perf pascal_profile gpu_mpi_preflight; do \
	  test -x "$(ROOT)/_install/bin/$$x" || { echo "[FAIL] Missing executable: $$x" >&2; exit 1; }; \
	  readelf -d "$(ROOT)/_install/bin/$$x" | grep -qE 'NEEDED.*libmpi_gtl_cuda\.so' || { echo "[FAIL] Missing Cray CUDA GTL link: $$x" >&2; exit 1; }; \
	  readelf -d "$(ROOT)/_install/bin/$$x" | grep -qE 'NEEDED.*libcudart\.so\.12' || { echo "[FAIL] Missing CUDA 12 runtime: $$x" >&2; exit 1; }; \
	  if readelf -d "$(ROOT)/_install/bin/$$x" | grep -qE 'NEEDED.*libcudart\.so\.13'; then echo "[FAIL] CUDA 13 binary not allowed: $$x" >&2; exit 1; fi; \
	done; \
	echo '[PASS] Five binaries link Cray GPU GTL and CUDA 12 (no CUDA 13).'

clean-build:
	rm -rf "$(ROOT)/_build" "$(ROOT)/_install"
	rm -f "$(ROOT)/BUILD_COMPLETED" "$(ROOT)/build_manifest.txt" "$(ROOT)/build_linkage.txt"

help:
	@echo 'Run from the package root:'
	@echo '  make'
	@echo '  make verify'
