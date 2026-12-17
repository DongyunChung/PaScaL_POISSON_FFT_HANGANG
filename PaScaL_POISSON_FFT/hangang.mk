# Hangang PaScaL wrapper. Uses the project's original PaScaL lowercase makefile underneath.
SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all
BUILD_JOBS ?= 8
ROOT ?= $(abspath ..)

.PHONY: all
all:
	set -euo pipefail
	CUDECOMP_HOME="$(ROOT)/_install/cudecomp"
	BIN="$(ROOT)/_install/bin"
	mkdir -p "$$BIN"
	[[ -f "$$CUDECOMP_HOME/lib/libcudecomp.so" ]] || { echo '[ERROR] build cuDecomp first.' >&2; exit 2; }
	GPU_PROFILE_FLAGS="$${HANGANG_GPU_FLAGS},lineinfo"

	$(MAKE) -f makefile clean FC="$$HANGANG_FC"
	$(MAKE) -f makefile -j "$(BUILD_JOBS)" debug-c2i-direct \
	  FC="$$HANGANG_FC" \
	  CPU_ARCH_FLAGS="$${HANGANG_CPU_ARCH_FLAGS:-}" \
	  GPU_ARCH_FLAGS="$$GPU_PROFILE_FLAGS" \
	  CUDECOMP_HOME="$$CUDECOMP_HOME"
	install -m 0755 run/examples_debug_c2i_direct.exe "$$BIN/pascal_profile"

	$(MAKE) -f makefile -j "$(BUILD_JOBS)" perf-c2i-direct \
	  FC="$$HANGANG_FC" \
	  CPU_ARCH_FLAGS="$${HANGANG_CPU_ARCH_FLAGS:-}" \
	  GPU_ARCH_FLAGS="$$HANGANG_GPU_FLAGS" \
	  CUDECOMP_HOME="$$CUDECOMP_HOME"
	install -m 0755 run/examples_perf_c2i_direct.exe "$$BIN/pascal_perf"

	echo '[PASS] PaScaL perf/profile built.'
