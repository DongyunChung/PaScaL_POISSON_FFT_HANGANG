# Hangang wrapper for 2DECOMP&FFT CMake project.
SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all
BUILD_JOBS ?= 8
ROOT ?= $(abspath ../../..)

.PHONY: all
all:
	set -euo pipefail
	for v in HANGANG_MPI_FC HANGANG_CMAKE_BIN HANGANG_LIBFABRIC_LIB; do
	  [[ -n "$${!v:-}" ]] || { echo "[ERROR] missing environment variable: $$v" >&2; exit 2; }
	done
	D2D_SOURCE="$(CURDIR)"
	D2D_BUILD="$(ROOT)/_build/decomp2d_hangang_cc90"
	D2D_INSTALL="$(ROOT)/_install/decomp2d"
	FABRIC_FLAGS="-Wl,-rpath-link,$$HANGANG_LIBFABRIC_LIB -Wl,-rpath,$$HANGANG_LIBFABRIC_LIB"

	"$$HANGANG_CMAKE_BIN" \
	  "-S" "$$D2D_SOURCE" \
	  "-B" "$$D2D_BUILD" \
	  "-DCMAKE_BUILD_TYPE=Release" \
	  "-DCMAKE_EXE_LINKER_FLAGS=$$FABRIC_FLAGS" \
	  "-DCMAKE_SHARED_LINKER_FLAGS=$$FABRIC_FLAGS" \
	  "-DCMAKE_INSTALL_PREFIX=$$D2D_INSTALL" \
	  "-DCMAKE_INSTALL_LIBDIR=lib" \
	  "-DCMAKE_Fortran_COMPILER=$$HANGANG_MPI_FC" \
	  "-DBUILD_TARGET=mpi" \
	  "-DFFT_Choice=generic" \
	  "-DBUILD_SHARED_LIBS=OFF" \
	  "-DBUILD_TESTING=OFF"
	"$$HANGANG_CMAKE_BIN" --build "$$D2D_BUILD" --parallel "$(BUILD_JOBS)"
	"$$HANGANG_CMAKE_BIN" --install "$$D2D_BUILD"
	[[ -f "$$D2D_INSTALL/lib/libdecomp2d.a" ]] || { echo '[ERROR] Missing 2DECOMP library.' >&2; exit 4; }
	echo '[PASS] 2DECOMP built and installed.'
