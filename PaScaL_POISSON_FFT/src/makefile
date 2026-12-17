PROJECT_ROOT = ..
include $(PROJECT_ROOT)/makefile.inc

MODE ?= debug
BUILD_FLAGS ?=

LIB = libfft_poisson.a
OBJDIR = ./obj/$(MODE)
LIBDIR = ../lib/$(MODE)
INCLUDEDIR = ../include/$(MODE)

SRCFILES = para_range.f90 fft_cudecomp_bridge.f90 fft_3d_poisson.f90
OBJS = $(addprefix $(OBJDIR)/, $(SRCFILES:.f90=.o))

PaScaL_HOME = ../PaScaL_TDMA
PaScaLINC = -I$(PaScaL_HOME)/include/$(MODE)
PaScaLLIB = -L$(PaScaL_HOME)/lib/$(MODE) -lpascal_tdma

# This target builds a static archive, so only CUDA library search paths
# are useful here; -Wl,-rpath belongs on final executable link commands.
# Make's $(if ...) treats literal commas as separators (the previous expression
# silently truncated -Wl,-rpath,... to an invalid standalone -Wl).
CUDA_MATH_LFLAGS = $(if $(strip $(HANGANG_CUDA_MATH_LIB_DIR)),-L$(HANGANG_CUDA_MATH_LIB_DIR))
NVTXFLAGS = -L$(CUDA_HOME)/lib64 $(CUDA_MATH_LFLAGS)
CUDA_FLAGS = -cuda -cudalib=cufft,cublas -Minfo=accel $(GPU_ARCH_FLAGS)
ACC_FLAGS = -acc=gpu
PRECISION_FLAGS = -DDOUBLE_PRECISION
CUDECOMP_HOME ?= ../_install/cudecomp
CUDECOMP_FLAGS = -I$(CUDECOMP_HOME)/include -DPOISSON_USE_CUDECOMP
FC_FLAGS = $(CUDA_FLAGS) $(ACC_FLAGS) $(PRECISION_FLAGS) \
           $(PaScaLINC) $(PaScaLLIB) $(NVTXFLAGS) $(CUDECOMP_FLAGS) \
           $(BUILD_FLAGS)

all: $(OBJDIR) $(LIBDIR) $(INCLUDEDIR) $(LIBDIR)/$(LIB)

$(OBJDIR):
	mkdir -p $@

$(LIBDIR):
	mkdir -p $@

$(INCLUDEDIR):
	mkdir -p $@

$(OBJDIR)/%.o: %.f90 | $(OBJDIR)
	$(FC) $(FLAG) -c $< -o $@ -module $(OBJDIR) -I$(OBJDIR) $(FC_FLAGS)

$(OBJDIR)/fft_3d_poisson.o: $(OBJDIR)/fft_cudecomp_bridge.o

$(LIBDIR)/$(LIB): $(OBJS) | $(LIBDIR) $(INCLUDEDIR)
	ar rcs $@ $(OBJS)
	cp $(OBJDIR)/*.mod $(INCLUDEDIR)/

clean:
	rm -rf ./obj/debug* ./obj/perf*
	rm -rf ../lib/debug* ../lib/perf*
	rm -rf ../include/debug* ../include/perf*
	rm -rf $(PROJECT_ROOT)/run/data

rm:
	rm -rf $(PROJECT_ROOT)/run/data

.PHONY: all clean rm
