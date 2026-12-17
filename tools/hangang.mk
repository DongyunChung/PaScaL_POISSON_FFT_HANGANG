# Hangang GPU/MPI preflight utility wrapper.
SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all
ROOT ?= $(abspath ..)

.PHONY: all
all:
	set -euo pipefail
	BIN="$(ROOT)/_install/bin"
	mkdir -p "$$BIN"
	cuda_lib=''
	for candidate in "$$CUDA_HOME/lib64" "$$CUDA_HOME/lib" "$$CUDA_HOME"/targets/*/lib; do
	  if [[ -f "$$candidate/libcudart.so" ]]; then cuda_lib="$$candidate"; break; fi
	done
	[[ -n "$$cuda_lib" ]] || { echo '[ERROR] libcudart.so was not found under CUDA_HOME.' >&2; exit 5; }
	"$$HANGANG_MPI_CXX" -std=c++17 -O2 \
	  "-I$$CUDA_HOME/include" \
	  gpu_mpi_preflight.cpp \
	  "-L$$cuda_lib" -Wl,-rpath,"$$cuda_lib" -lcudart \
	  -Wl,--no-as-needed "$$HANGANG_MPI_GTL_SO" -Wl,--as-needed \
	  -Wl,-rpath,"$$(dirname "$$HANGANG_MPI_GTL_SO")" \
	  "-o" "$$BIN/gpu_mpi_preflight"
	[[ -x "$$BIN/gpu_mpi_preflight" ]] || { echo '[ERROR] preflight build failed.' >&2; exit 6; }
	echo '[PASS] GPU/MPI preflight built.'
