# Hangang comparison default. Keep this synchronized with ../libs.mk because
# the CaNS Makefile can regenerate that included file from this template.
DECOMP2D_HOME ?= ./_install/decomp2d
CUDECOMP_HOME ?= ./_install/cudecomp

override LIBS += -L$(DECOMP2D_HOME)/lib -ldecomp2d
override INCS += -I$(DECOMP2D_HOME)/include
override LIBS += -L$(CUDECOMP_HOME)/lib \
                 -Wl,-rpath,$(abspath $(CUDECOMP_HOME)/lib) \
                 -lcudecomp_fort -lcudecomp
override INCS += -I$(CUDECOMP_HOME)/include
# NVHPC 26.3 on Hangang: CUDA math libs are in math_libs/12.9/lib64
# (or targets/<arch>/lib), not necessarily CUDA_HOME/lib64.  The env
# script validates and exports this path before the Makefile build.
ifneq ($(strip $(HANGANG_CUDA_MATH_LIB_DIR)),)
override LIBS += -L$(HANGANG_CUDA_MATH_LIB_DIR) \
                 -Wl,-rpath,$(HANGANG_CUDA_MATH_LIB_DIR)
endif
override LIBS += -cudalib=cufft
