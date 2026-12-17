# Hangang CaNS wrapper. Uses the project's original CaNS/Makefile underneath.
SHELL := /bin/bash
.ONESHELL:
.DEFAULT_GOAL := all
BUILD_JOBS ?= 8
ROOT ?= $(abspath ..)

.PHONY: all
all:
	set -euo pipefail
	D2D_HOME="$(ROOT)/_install/decomp2d"
	CUDECOMP_HOME="$(ROOT)/_install/cudecomp"
	BIN="$(ROOT)/_install/bin"
	mkdir -p "$$BIN"
	[[ -f "$$D2D_HOME/lib/libdecomp2d.a" ]] || { echo '[ERROR] build 2DECOMP first.' >&2; exit 2; }
	[[ -f "$$CUDECOMP_HOME/lib/libcudecomp.so" ]] || { echo '[ERROR] build cuDecomp first.' >&2; exit 2; }

	GPU_PROFILE_FLAGS="$${HANGANG_GPU_FLAGS},lineinfo"

	$(MAKE) -f Makefile clean BUILD_CONFIG_FILE=build_hangang_perf.conf FC="$$HANGANG_FC"
	$(MAKE) -f Makefile -j "$(BUILD_JOBS)" \
	  BUILD_CONFIG_FILE=build_hangang_perf.conf \
	  FC="$$HANGANG_FC" GPU_ARCH_FLAGS="$$HANGANG_GPU_FLAGS" \
	  CPU_ARCH_FLAGS="$${HANGANG_CPU_ARCH_FLAGS:-}" \
	  DECOMP2D_HOME="$$D2D_HOME" CUDECOMP_HOME="$$CUDECOMP_HOME"
	install -m 0755 build/cans "$$BIN/cans_perf"

	$(MAKE) -f Makefile clean BUILD_CONFIG_FILE=build_hangang_profile.conf FC="$$HANGANG_FC"
	$(MAKE) -f Makefile -j "$(BUILD_JOBS)" \
	  BUILD_CONFIG_FILE=build_hangang_profile.conf \
	  FC="$$HANGANG_FC" GPU_ARCH_FLAGS="$$GPU_PROFILE_FLAGS" \
	  CPU_ARCH_FLAGS="$${HANGANG_CPU_ARCH_FLAGS:-}" \
	  DECOMP2D_HOME="$$D2D_HOME" CUDECOMP_HOME="$$CUDECOMP_HOME"
	install -m 0755 build/cans "$$BIN/cans_profile"

	echo '[PASS] CaNS perf/profile built.'
